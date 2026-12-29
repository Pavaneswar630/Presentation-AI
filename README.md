# Presentation AI: Real-Time Speech & Body Language Coaching System

[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8.svg?style=flat&logo=opencv)](https://opencv.org)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-00C7B7.svg?style=flat&logo=google)](https://mediapipe.dev)
[![FAISS](https://img.shields.io/badge/FAISS-HNSW_M=16-blue.svg?style=flat)](https://github.com/facebookresearch/faiss)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org)
[![Latency Budget](https://img.shields.io/badge/Latency_Budget-22ms_target-blue.svg?style=flat)](#latency-budget)
[![LangGraph](https://img.shields.io/badge/LangGraph-Stateful_QA-7B61FF.svg?style=flat)](#module-5-interactive-qa-and-live-probes)
[![Tests](https://img.shields.io/badge/Tests-RAG_API_QA-brightgreen.svg?style=flat)](#automated-test-results)

**Presentation AI** is an asynchronous AI coaching system for live presentation delivery and slide-grounded interview practice. It combines real-time MediaPipe pose tracking, speech analytics, metadata-preserving document ingestion, BM25/dense/hybrid retrieval, a LangGraph Q&A coach, and a PyTorch/NumPy post-session analytics report.

## Grounded Q&A Coach

Presentation and notes are ingested as metadata-preserving chunks (`doc_id`, `section`, `chunk_id`). The coaching loop uses LangGraph when `langgraph` is installed and retains a dependency-free fallback otherwise. Lexical, dense, and reciprocal-rank-fusion hybrid retrieval can be benchmarked against the real grounded JSONL corpus.

```bash
python eval/run_retrieval_eval.py --corpus-mode eval_only
python eval/run_retrieval_eval.py --require-bge --json-out eval/results.json
python eval/run_judge_eval.py
```

Human calibration is recorded in `eval/qa_human_labels.jsonl`. The judge report only counts rows with both a human score and an LLM score, and it reports exact and 4-band agreement plus disagreements.

REST coaching endpoints:

```text
POST /api/v1/sessions/{session_id}/coach/start
POST /api/v1/sessions/{session_id}/coach/answer
```

---

## Table of Contents
1. [System Architecture & Data Flows](#system-architecture--data-flows)
2. [Core Subsystems](#core-subsystems)
   - [Module 1: Dual-Threaded Video & Pose Pipeline](#module-1-dual-threaded-video--pose-pipeline-video_pipeline)
   - [Module 2: Offline FAISS HNSW RAG Pipeline](#module-2-offline-faiss-hnsw-rag-pipeline-rag_engine)
   - [Module 3: Post-Session PyTorch Analytics Engine](#module-3-post-session-pytorch-analytics-engine-analytics)
   - [Module 4: FastAPI & WebSocket Server](#module-4-fastapi--websocket-server-api)
   - [Module 5: Interactive Q&A and Live Probes](#module-5-interactive-qa-and-live-probes)
3. [Interactive Web UI Dashboard](#interactive-web-ui-dashboard)
   - [Live Coaching HUD Mode](#live-coaching-hud-mode)
   - [Post-Session Diagnostic Report Mode](#post-session-diagnostic-report-mode)
   - [Audience Q&A Simulator](#audience-qa-simulator)
4. [Charts & Visual Graphs](#charts--visual-graphs)
5. [Automated Test Results & Benchmarks](#automated-test-results--benchmarks)
6. [API & WebSocket Protocol Specification](#api--websocket-protocol-specification)
7. [Directory Structure](#directory-structure)
8. [Quickstart Guide](#quickstart-guide)

---

## System Architecture & Data Flows

```mermaid
graph TD
    subgraph Client ["Client Browser (frontend/)"]
        Webcam["Webcam (HTML5 Canvas @ 30 FPS)"]
        Mic["Microphone (Web Speech STT)"]
        LiveHUD["Live Coaching HUD Overlay"]
        ReportView["Post-Session Report & Radar Charts"]
        QASimulator["Audience Q&A Simulator"]
    end

    subgraph API ["FastAPI Gateway (api/)"]
        WSRouter["WebSocket Stream (/ws/v1/session/{id})"]
        REST["REST API (/api/v1/sessions)"]
        SessionMgr["SessionManager & State Store"]
        QAGenerator["Question Generator"]
    end

    subgraph VisionPipeline ["Video Pipeline (video_pipeline/)"]
        Worker1["Thread 1: FrameCaptureWorker (Ring Buffer max=2)"]
        Worker2["Thread 2: PoseInferenceWorker (MediaPipe Pose)"]
        PostureMath["PostureStabilityCalculator (measured latency)"]
    end

    subgraph Analytics ["Analytics Engine (analytics/)"]
        TelemetryBuffer["Telemetry Time-Series Store"]
        PyTorchPosture["PyTorch Stability Processor"]
        SpeechCadence["WPM & Filler Word Engine"]
        ReportAggregator["SessionDataAggregator"]
    end

    subgraph RAG ["Offline RAG Engine (rag_engine/)"]
        Corpus["1,000 Speech Transcripts"]
        Chunker["256-Token Chunker (32 overlap)"]
        BGE["BGE-large-en Embedder (1024-d)"]
        HNSW["FAISS IndexHNSWFlat (M=16, ef=64)"]
        Retriever["CoachingRetriever (Defect Queries)"]
        QuestionRAG["Question Context Retrieval"]
    end

    Webcam -->|Base64 JPEG @ 30 FPS| WSRouter
    Mic -->|Audio Tokens| WSRouter
    WSRouter --> Worker1
    Worker1 -->|Stale-frame drop buffer| Worker2
    Worker2 --> PostureMath
    PostureMath -->|Live Landmarks & Telemetry| WSRouter
    PostureMath --> TelemetryBuffer
    WSRouter -->|HUD Alerts & live_metrics| LiveHUD

    REST --> SessionMgr
    SessionMgr -->|Trigger Post-Session| ReportAggregator
    TelemetryBuffer --> PyTorchPosture
    TelemetryBuffer --> SpeechCadence
    PyTorchPosture --> ReportAggregator
    SpeechCadence --> ReportAggregator
    Corpus --> Chunker --> BGE --> HNSW --> Retriever
    HNSW --> QuestionRAG
    ReportAggregator -->|Defect Query| Retriever
    Retriever -->|Top-3 Coaching Advice| ReportAggregator
    ReportAggregator -->|PostSessionReport JSON| REST
    REST --> ReportView
    WSRouter -->|Recent speech tokens| SessionMgr
    SessionMgr --> QAGenerator
    QAGenerator --> QuestionRAG
    QAGenerator -->|Targeted questions| REST
    REST --> QASimulator
    QAGenerator -->|Live probe| WSRouter
    WSRouter --> QASimulator
```

---

## Core Subsystems

### Module 1: Dual-Threaded Video & Pose Pipeline (`video_pipeline/`)

The computer vision pipeline decouples video frame ingestion from neural network inference using dedicated OS worker threads and a bounded queue (`queue.Queue(maxsize=2)` with `drop_stale=True`). The 30 FPS figure is a target, not a measured guarantee; runtime FPS and dropped frames are reported from observed processing.

```
+---------------------------------------------------------------------------------------+
|                             DUAL-THREADED VIDEO PIPELINE                              |
+---------------------------------------------------------------------------------------+
 [ Webcam / WebSocket Stream ]
              |
              v
     +------------------+     Non-blocking put()      +-----------------------+
     | FrameCapture     | --------------------------> | Bounded Queue         |
     | Worker (Thread 1)|  (Drops oldest if full)     | (maxsize=2, drop_old) |
     +------------------+                             +-----------------------+
                                                                  |
                                                           get_nowait()
                                                                  v
                                                      +-----------------------+
                                                      | PoseInferenceWorker   |
                                                      |       (Thread 2)      |
                                                      |  MediaPipe Pose Graph |
                                                      +-----------------------+
                                                                  |
                                                                  v
                                                      +-----------------------+
                                                      | Posture Calculator    |
                                                      | (Spine, Shoulder, Hand|
                                                      +-----------------------+
                                                                  |
                                                                  v
                                                      [ Live Telemetry / 22ms Budget Check ]
```

#### Latency Budget & Webcam Measurement
The default `max_latency_sla_ms` setting is a **22 ms per-frame budget/target**, not a measured steady-state guarantee. Runtime telemetry separates camera read time (`capture_ms`), queue wait, color conversion, MediaPipe processing, posture calculation, total capture-to-result latency, and stale-frame drops. Live `pipeline_fps` is an observed moving estimate; the benchmark reports processed frames divided by the timed session duration.

Run a real, 60-second webcam measurement at a requested 640×480 resolution (the camera may negotiate a different actual resolution):

```bash
python scripts/benchmark_pose_webcam.py --camera-index 0 --duration-seconds 60 --width 640 --height 480 --output reports/webcam_benchmark.json
```

For MediaPipe's Tasks API, download the [Pose Landmarker Lite model](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task) and provide its local path using `--model-asset-path` or `PRES_AI_POSE_MODEL_ASSET_PATH`. The JSON report records actual resolution, captured/processed frames, processed-frame FPS, mean/p95 capture and MediaPipe times, queue wait, total latency, drop count, and frames with real MediaPipe landmarks versus synthetic fallback. The automated blank-frame tests are functional tests only; they are not hardware performance measurements.

**Recorded local run:** 60 seconds at 640×480 produced 1,764 processed frames (**29.4 FPS**); MediaPipe detected poses on 1,653 frames. Mean/p95 total latency was 61.66/88.21 ms, with 6 stale frames dropped and 0 frames within the 22 ms budget. Full measurements are in [`reports/webcam_benchmark.json`](reports/webcam_benchmark.json). These are observations from this machine, not a guarantee for other hardware.

#### Kinematic Formulations
1. **Shoulder Asymmetry Tilt ($\theta_{shoulder}$):**
   $$\theta_{shoulder}(t) = \left| \arctan2(y_{R\_shoulder} - y_{L\_shoulder}, \, x_{R\_shoulder} - x_{L\_shoulder}) \right| \times \frac{180^\circ}{\pi}$$
2. **Spine Plumb-Line Deviation ($\phi_{spine}$):**
   $$\vec{P}_{mid\_shoulder} = \frac{\vec{P}_{11} + \vec{P}_{12}}{2}, \quad \vec{P}_{mid\_hip} = \frac{\vec{P}_{23} + \vec{P}_{24}}{2}$$
   $$\vec{V}_{spine} = \vec{P}_{mid\_shoulder} - \vec{P}_{mid\_hip} = \begin{pmatrix} v_x \\ v_y \end{pmatrix}$$
   $$\phi_{spine}(t) = \arccos\left(\mathrm{clip}\left(\frac{-v_y}{\sqrt{v_x^2 + v_y^2}}, -1.0, 1.0\right)\right) \times \frac{180^\circ}{\pi}$$
3. **Hand Kinetic Jitter Velocity ($v_{hand}$):**
   $$v_{wrist}(t) = \frac{\|\vec{P}_{wrist}(t) - \vec{P}_{wrist}(t - \Delta t)\|_2}{\Delta t}, \quad v_{hand}(t) = \frac{v_{L\_wrist}(t) + v_{R\_wrist}(t)}{2}$$

---

### Module 2: Offline FAISS HNSW RAG Pipeline (`rag_engine/`)

The RAG engine ingests slides and notes, creates metadata-preserving chunks, and provides lexical, dense, and reciprocal-rank-fusion hybrid retrieval.

* **Grounded ingestion:** [`rag_engine/ingest.py`](rag_engine/ingest.py) loads PDF, PPTX, DOCX, Markdown, text, and JSONL inputs. Each chunk preserves `doc_id`, `section`, `chunk_id`, source, and document metadata.
* **Lexical index:** Dependency-free Okapi BM25 for reproducible lexical baselines.
* **Dense index:** **FAISS HNSW (`M=16`)** with 1024-dimensional normalized `BAAI/bge-large-en-v1.5` embeddings.
* **Hybrid index:** Reciprocal-rank fusion combines BM25 and dense rankings.
* **Chunking Strategy:** 256 tokens per chunk with 32 tokens overlap.
* **Graph Parameters:** $M = 16$ bidirectional edges, $efConstruction = 64$, with `efSearch` values of `32`, `64`, or `128` swept by the benchmark.
* **Embeddings:** `BAAI/bge-large-en-v1.5` dense vectors (L2-normalized to equate inner product with cosine similarity). If `sentence-transformers` or the model fails to load, `BGEEmbedder` logs `EMBEDDING_BACKEND=hash_fallback` explicitly and refuses to label fallback runs as `bge-large-en`.
* **Passage-Grounded Evaluation:** Evaluated via [`eval/run_retrieval_eval.py`](eval/run_retrieval_eval.py) against `eval/corpus.jsonl` and `eval/retrieval_eval.jsonl` (46 queries: 40 exact-passage in-scope queries, 2 ambiguous queries, and 4 out-of-scope queries).

Run the benchmark with:

```bash
python eval/run_retrieval_eval.py --corpus-mode eval_only
python eval/run_retrieval_eval.py --require-bge --json-out eval/results.json
```

**Measured grounded run (`efSearch=32`, 2026-12-28):**

| Variant | Recall@3 | MRR@3 | Chunk-1 R@3 | p50 |
| :--- | ---: | ---: | ---: | ---: |
| BM25 | 0.950 | 0.829 | 3/4 | 0.13 ms |
| Hash fallback control | 0.350 | 0.200 | 1/4 | 0.23 ms |
| Hybrid RRF (BM25 + hash control) | 0.825 | 0.613 | 3/4 | 0.35 ms |
| FAISS HNSW + BGE-large-en | 0.975 | 0.933 | 4/4 | 265.71 ms |
| Hybrid RRF (BM25 + BGE-large-en) | 0.975 | 0.925 | 4/4 | 264.90 ms |

These measurements match [`docs/rag_benchmark.md`](docs/rag_benchmark.md). Dense p50 latency is runtime/model dependent and is not a latency guarantee.

---

### Module 3: Post-Session PyTorch Analytics Engine (`analytics/`)

PyTorch is used only after a coaching session ends, when accumulated telemetry time-series are analyzed to synthesize a structured [`PostSessionReport`](analytics/models.py). Live pose inference uses MediaPipe; PyTorch is not part of the live frame path.

#### 1. PyTorch Posture Stability Tensor Equation
Given temporal angle and kinetic tensors $\mathbf{\Theta} \in \mathbb{R}^N, \mathbf{\Phi} \in \mathbb{R}^N, \mathbf{V}_{hand} \in \mathbb{R}^N$:
$$\sigma^2_\theta = \mathrm{Var}(\mathbf{\Theta}), \quad \sigma^2_\phi = \mathrm{Var}(\mathbf{\Phi}), \quad \bar{v}_{hand} = \mathrm{Mean}(\mathbf{V}_{hand})$$
$$S_{posture} = 100 \cdot \exp\left( - \left[ \alpha \sigma^2_\theta + \beta \sigma^2_\phi + \gamma \bar{v}_{hand} \right] \right)$$
*(Calibrated parameters: $\alpha = 0.03, \beta = 0.05, \gamma = 3.00$)*.

#### 2. Speaking Cadence (WPM) & Filler Word Analytics
* **Sliding Window Cadence:** Calculates Words Per Minute across sliding 15-second windows.
* **Pacing Score:** $S_{pacing} = \max\left(0, 100 - 1.5 \cdot |\mathrm{WPM} - 145|\right)$.
* **Filler Disfluency Tracking:** High-speed regex token matching across single ("um", "uh", "like") and multi-word fillers ("you know", "sort of", "kind of").
* **Defect Detection:** Automatically flags `SLUMPED_POSTURE`, `SHOULDER_ASYMMETRY`, `EXCESSIVE_FIDGETING`, `FILLER_WORD_CLUSTER`, `RAPID_PACING`, and queries the RAG engine for matching diagnostic coaching advice.

---

### Module 4: FastAPI & WebSocket Server (`api/`)

* **Asynchronous REST Lifecycle Endpoints:**
  * `POST /api/v1/sessions/start`: Allocates session buffer and pipeline instance.
  * `POST /api/v1/sessions/{session_id}/stop`: Gracefully halts workers and compiles report.
  * `GET /api/v1/sessions/{session_id}/report`: Returns full structured evaluation JSON.
  * `POST /api/v1/sessions/{session_id}/generate-questions`: Generates transcript-aware evaluator questions and answer guidance.
  * `GET /api/v1/health`: System health and component status.
* **Full-Duplex WebSocket Endpoint (`/ws/v1/session/{session_id}`):**
  * Handshake `connection_ack` negotiation.
  * Ingests Base64 JPEG frames and audio tokens.
  * Accepts `request_live_probes` and broadcasts a `live_probe_question` based on recent speech.
  * Broadcasts discrete `live_metrics` (including measured FPS and latency-budget comparison) and `coaching_alert` notifications.

### Module 5: Interactive Q&A and Live Probes

The question generator analyzes transcript text or timestamped speech tokens to identify key topics, claims, and quantifiable metrics. It searches retrieved presentation context, then generates targeted evaluator questions with a rationale and suggested answer strategy.

The grounded coach adds a stateful [`LangGraph` loop](rag_engine/qa_coach_graph.py) with these state fields:

* `slides_index`, `question`, `user_answer`, `retrieved_chunks`, `score`
* `feedback`, `follow_up_count`, and `history`

The graph retrieves grounded context, asks a focused question, scores the answer for factual grounding, completeness, and clarity, then routes weak answers to a follow-up or advances to the next topic.

* **Targeted questions:** Request 1–10 questions (3 by default) at foundational, probing, or challenging difficulty. Categories include Critical Thinking, Clarification, Feasibility, and Business Impact.
* **Live probes:** A WebSocket request generates an immediate prompt based on speech from the last 30 seconds, such as asking for the baseline behind a cited metric.
* **Grounded coaching:** `POST /api/v1/sessions/{session_id}/coach/start` starts a slide-grounded loop; `POST /api/v1/sessions/{session_id}/coach/answer` returns a score, feedback, retrieved evidence, and the next action.
* **Response delivery:** Question generation currently returns a completed JSON response over REST; live probes are discrete WebSocket events. The backend does not currently expose SSE or token-by-token generation.
* **Provider options:** Set `GEMINI_API_KEY` or `OPENAI_API_KEY` to use an LLM. `PRES_AI_LLM_PROVIDER`, `PRES_AI_LLM_MODEL`, and `PRES_AI_LLM_BASE_URL` optionally configure the provider, model, and OpenAI-compatible endpoint. With no key, generation uses the built-in offline heuristic and does not require network access.
* **Resilience:** External requests are asynchronous and retried for transient failures; unavailable or unsuccessful providers fall back to offline generation.

---

## Interactive Web UI Dashboard

The built-in web dashboard is served directly by the backend at `http://localhost:8000`.
Live transcription uses the browser Web Speech API and requires a supported browser and microphone permission. Recognition errors are shown in the live transcript panel; ending a session waits for the final transcript and websocket messages before generating its report.

### Live Coaching HUD Mode

The following HUD values are illustrative UI copy, not a measured webcam result.

```
+---------------------------------------------------------------------------------------------------+
|  PRESENTATION AI  [v1.0 Real-Time]         LATENCY: 17.3 ms (22ms budget)   FPS: 30.1   TIME: 03:24  |
+---------------------------------------------------------------------------------------------------+
|  [ Start Session ]  [ End & Analyze ]  [x] Demo Synthetic Feed   [x] Speech STT   Status: Streaming|
+--------------------------------------------------------------------+------------------------------+
|                                                                    |   POSTURE STABILITY INDEX    |
|   +------------------------------------------------------------+   |   [======== 94.6 ========]   |
|   |  ⚠️ POSTURE ALERT: Slumped Spine Detected (14.2°)          |   |   Target >85 for confidence  |
|   |------------------------------------------------------------|   +------------------------------+
|   |                         (O) Nose                           |   |   SPEAKING CADENCE (WPM)     |
|   |                          |                                 |   |   148 WPM [======|===    ]   |
|   |             L.Sh (O)-----+-----(O) R.Sh                    |   |   Optimal: 130 - 160 WPM     |
|   |                    \     |     /                           |   +------------------------------+
|   |                     \  Spine  /                            |   |   VERBAL FILLERS DETECTED    |
|   |             L.Wr (O) \   |   / (O) R.Wr                    |   |   3 count  [ 1.4% ratio ]    |
|   |                       (O)-(O)                              |   |   Disfluencies: um, uh, like |
|   |                       L.Hip R.Hip                          |   +------------------------------+
|   |------------------------------------------------------------|   |   LIVE SPEECH STREAM         |
|   | SHOULDER TILT: 0.8°  |  SPINE PLUMB: 2.1°  | JITTER: 0.012 |   |   "today we will present..." |
|   +------------------------------------------------------------+   +------------------------------+
+---------------------------------------------------------------------------------------------------+
```

### Post-Session Diagnostic Report Mode

```
+---------------------------------------------------------------------------------------------------+
|  PRESENTATION EVALUATION REPORT  [ sess_883f9b20-1a42-4b71-b0e2-8874fa19e03d ]                     |
+---------------------------------------------------------------------------------------------------+
|  OVERALL SCORE  | POSTURE STABILITY |  AVERAGE CADENCE  |  FILLER WORDS  | WORDS SPOKEN | DURATION|
|      86.4       |       89.2        |      147 WPM      |   4 (1.2%)     |     442      |  03:02  |
+-----------------+-------------------+-------------------+----------------+--------------+---------+
|        5-AXIS RADAR SKILL CHART         |          TEMPORAL POSTURE & CADENCE DYNAMICS            |
|                  Posture                | 100% |-----------.._                  (Stability Score) |
|                 ( 89.2 )                |  80% |              '--..__--.._                        |
|              /            \             |  60% |                                                  |
|        Energy              Pacing       | 160  |        _/\_                  (Cadence WPM)       |
|       ( 82.0 )            ( 92.5 )      | 140  |__/\_--'    '--_/\_--                             |
|          |                    |         |   0s           60s          120s          180s          |
|      Clarity ————————————— Gestures     |                                                         |
|     ( 88.0 )              ( 80.5 )      |                                                         |
+-----------------------------------------+---------------------------------------------------------+
| DETECTED DELIVERY DEFECTS               | RAG COACHING RECOMMENDATIONS (FAISS HNSW, M=16)         |
| * SLUMPED_POSTURE (30s - 45s) [MODERATE]| * Upper Torso Alignment & Confidence Projection [89%]   |
|   Spine tilt deviation peaked at 14.2°  |   "When transitioning slides, anchor feet shoulder-width|
| * FILLER_WORD_CLUSTER (75s - 88s) [LOW] | * Cadence Modulation & Deliberate Pausing [87%]         |
|   Cluster of 4 fillers in 13 seconds    |   "Replace vocalized fillers with 2-second silent pause"|
+---------------------------------------------------------------------------------------------------+
```

### Audience Q&A Simulator

After a session, use **Generate Audience Questions** in the report to create three practice questions from the session transcript by default. Each card displays the question category, why an evaluator might ask it, and a recommended answer strategy. Live practice is also available in the HUD with **Ask me a live question**; the question is based on speech from the last 30 seconds and appears in the live-probe panel. The REST endpoint also accepts `question_count`, `difficulty`, and `focus_area`.

For slide-grounded coaching, use the new `/coach/start` and `/coach/answer` endpoints. The coach is backed by `eval/corpus.jsonl` until a real uploaded corpus is configured.

---

## Charts & Visual Graphs

### 1. 5-Axis Skill Dimension Breakdown
Visualizes delivery attributes across the normalized 0–100 rubric:

```
          [Posture Stability: 89.2]
                     ^
                     |
[Energy: 82.0] <-----+-----> [Pacing Cadence: 92.5]
                    / \
                   /   \
                  v     v
   [Verbal Clarity: 88] [Gesture Expressiveness: 80.5]
```

### 2. Video Pipeline Measurement
Use `python scripts/benchmark_pose_webcam.py` for a hardware measurement. Synthetic test frames and the 22 ms budget are not evidence of real-camera FPS or latency.

### 3. FAISS HNSW Small-World Graph Link Topology ($M=16$)
```
Layer 2 (Express):       (Doc 012) -----------------------------> (Doc 841)
                            |                                        |
Layer 1 (Sub-Cluster):   (Doc 012) -------------> (Doc 412) ----> (Doc 841)
                            |                         |              |
Layer 0 (Base Graph):    (Doc 012) <-> (Doc 095) <-> (Doc 412) <-> (Doc 841)
                         [Coaching Chunks with M=16 Bidirectional Edges]
```

---

## Automated Test Results & Benchmarks

The test suite covers the video pipeline, RAG engine, grounded ingestion, LangGraph coaching, analytics, APIs, and interactive question generation. Run it locally to refresh the exact result count:

```bash
python -m pytest tests -v
```

### Test Suite Execution Table

| # | Test Module | Test Name | Purpose / Assertion | Duration | Status |
|---|---|---|---|---|---|
| 1 | `tests/test_video_pipeline.py` | `test_posture_calculator_upright_baseline` | Validates upright posture yields $0.0^\circ$ tilt and $>90$ stability | 0.05s | **PASSED** |
| 2 | `tests/test_video_pipeline.py` | `test_posture_calculator_shoulder_tilt_detection` | Confirms shoulder asymmetry triggers alert ($>20^\circ$) | 0.02s | **PASSED** |
| 3 | `tests/test_video_pipeline.py` | `test_frame_capture_worker_drop_stale` | Confirms queue `maxsize=2` drops 3 stale frames under overflow | 0.04s | **PASSED** |
| 4 | `tests/test_video_pipeline.py` | `test_dual_threaded_pose_pipeline_inference` | Synthetic-frame pipeline behavior and stage telemetry (not a hardware benchmark) | 0.28s | **PASSED** |
| 5 | `tests/test_rag_engine.py` | `test_transcript_chunker_sizes_and_overlap` | Verifies 256-token chunk size and 32-token overlap | 0.03s | **PASSED** |
| 6 | `tests/test_rag_engine.py` | `test_faiss_hnsw_indexer_indexing_and_search` | Verifies HNSW $M=16$ index construction and search | 0.08s | **PASSED** |
| 7 | `tests/test_rag_engine.py` | `test_coaching_retriever_defect_mapping` | Tests semantic defect translation to coaching advice | 0.05s | **PASSED** |
| 8 | `tests/test_rag_engine.py` | `test_rag_evaluation_harness_hit_rate_sla` | Enforces Recall@3 $\ge$ 0.820 only on real `bge-large-en` (skips on `EMBEDDING_BACKEND=hash_fallback`) | — | **GATED** |
| 9 | `tests/test_analytics.py` | `test_posture_stability_tensor_scoring` | Verifies PyTorch/NumPy exponential stability penalty | 0.04s | **PASSED** |
| 10 | `tests/test_analytics.py` | `test_posture_defect_detection` | Detects `SLUMPED_POSTURE` sustained intervals | 0.03s | **PASSED** |
| 11 | `tests/test_analytics.py` | `test_speech_cadence_and_filler_frequency` | Verifies 150 WPM cadence & filler disfluency tally | 0.06s | **PASSED** |
| 12 | `tests/test_analytics.py` | `test_session_aggregator_report_generation` | Validates complete `PostSessionReport` schema with RAG tips | 0.12s | **PASSED** |
| 13 | `tests/test_api.py` | `test_health_endpoint` | Verifies `GET /api/v1/health` readiness | 0.02s | **PASSED** |
| 14 | `tests/test_api.py` | `test_ui_index_served` | Verifies `GET /` serves HTML5 coaching UI | 0.03s | **PASSED** |
| 15 | `tests/test_api.py` | `test_session_lifecycle_rest_api` | Tests `start -> status -> stop -> report` lifecycle | 0.35s | **PASSED** |
| 16 | `tests/test_api.py` | `test_websocket_handshake_and_streaming` | Verifies WS handshake ACK, heartbeat, and frame streaming | 0.22s | **PASSED** |
| 17 | `tests/test_question_generator.py` | `test_transcript_segment_analyzer_metrics_and_claims` | Extracts transcript topics, claims, and metrics | — | **PASSED** |
| 18 | `tests/test_question_generator.py` | `test_llm_question_generator_with_rag_context` | Generates questions and retrieves FAISS coaching context | — | **PASSED** |
| 19 | `tests/test_question_generator.py` | `test_generator_accepts_spoken_tokens_and_requested_count` | Accepts speech tokens and honors requested question count | — | **PASSED** |
| 20 | `tests/test_question_generator.py` | `test_openai_compatible_provider_uses_async_client` | Verifies asynchronous OpenAI-compatible provider integration | — | **PASSED** |
| 21 | `tests/test_question_generator.py` | `test_rest_generate_questions_endpoint` | Checks question generation endpoint, defaults, and validation | — | **PASSED** |
| 22 | `tests/test_question_generator.py` | `test_websocket_request_live_probes` | Verifies recent speech drives the live-probe event | — | **PASSED** |

The suite should be reported from the local run rather than copying a historical pass count. Test skips may occur when real hardware or an external BGE model is unavailable.

---

## API & WebSocket Protocol Specification

### REST Endpoints
| Method | Path | Description | Success Response |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/sessions/start` | Initialize coaching session | `201 Created` (`session_id`, `websocket_url`) |
| `POST` | `/api/v1/sessions/{id}/stop` | Stop streaming & run PyTorch + RAG analytics | `200 OK` (`duration_seconds`, `report_url`) |
| `GET` | `/api/v1/sessions/{id}/report` | Retrieve structured evaluation JSON | `200 OK` (`PostSessionReport`) |
| `POST` | `/api/v1/sessions/{id}/generate-questions` | Generate transcript-aware audience questions (`question_count`, `difficulty`, optional `focus_area`) | `200 OK` (`QuestionGenerationResult`) |
| `POST` | `/api/v1/sessions/{id}/coach/start` | Start the slide-grounded LangGraph coaching loop | `200 OK` (`question`, `retrieved_chunks`) |
| `POST` | `/api/v1/sessions/{id}/coach/answer` | Score a user answer and route the next coaching action | `200 OK` (`score`, `feedback`, `history`) |
| `GET` | `/api/v1/sessions/{id}/status` | Live session telemetry & FPS | `200 OK` (`pipeline_fps`, `uptime_seconds`) |
| `GET` | `/api/v1/health` | System health & component readiness | `200 OK` (`status: "HEALTHY"`) |
| `GET` | `/` | Serves the web dashboard UI | `200 OK` (HTML) |

### WebSocket Protocol (`/ws/v1/session/{id}`)

#### Inbound Frame Packet (Client $\to$ Server)
```json
{
  "type": "frame_packet",
  "seq_id": 1420,
  "data": "/9j/4AAQSkZJRgABAQEASABIAAD... [Base64 JPEG Frame]"
}
```

#### Inbound Live-Probe Request and Outbound Probe Event
Request an immediate probe based on the session's last 30 seconds of speech:
```json
{ "type": "request_live_probes" }
```

The server responds with:
```json
{
  "event": "live_probe_question",
  "probe": {
    "prompt_text": "You just cited '35%'. What baseline supports that figure?",
    "trigger_phrase": "35%",
    "context": "Quantitative Verification Drill"
  }
}
```

The question-generation REST response includes `session_id`, `transcript_summary`, `targeted_questions` (question, category, rationale, and answer focus), `live_probes`, and `rag_context_used`.

#### Outbound Telemetry Event (Server $\to$ Client)
The example values below are illustrative and are not measured hardware results.
```json
{
  "event": "live_metrics",
  "seq_id": 1420,
  "pipeline_fps": 30.1,
  "latency": {
    "capture_ms": 2.8,
    "queue_wait_ms": 0.0,
    "color_convert_ms": 0.8,
    "mediapipe_ms": 12.6,
    "inference_ms": 13.4,
    "posture_calc_ms": 1.1,
    "total_latency_ms": 17.3,
    "drop_count": 0,
    "pose_backend": "mediapipe",
    "sla_satisfied": true
  },
  "posture": {
    "shoulder_tilt_degrees": 0.42,
    "spine_deviation_degrees": 2.15,
    "hand_movement_velocity": 0.014,
    "stability_index": 94.6
  }
}
```

---

## Directory Structure

```text
presentation_ai/
├── README.md                          # Comprehensive project documentation
├── requirements.txt                   # Production dependencies
├── config/
│   ├── __init__.py
│   └── settings.py                    # Pydantic Settings & latency-budget target
├── video_pipeline/
│   ├── __init__.py
│   ├── types.py                       # LandmarkPoint, KeyLandmarks, LatencyBreakdown
│   ├── camera_stream.py               # FrameCaptureWorker with bounded ring buffer
│   ├── posture_calculator.py          # Posture trigonometry & hand kinetic velocity
│   └── pose_worker.py                 # DualThreadedPosePipeline with measured stage telemetry
├── rag_engine/
│   ├── __init__.py
│   ├── chunker.py                     # 256-token chunker with 32-token overlap
│   ├── indexer.py                     # FAISS HNSW M=16 indexer & BGE-large-en embeddings
│   ├── retriever.py                   # CoachingRetriever for diagnostic defects
│   ├── ingest.py                      # PDF/PPTX/DOCX/Markdown/JSONL ingestion
│   ├── qa_coach_graph.py              # Stateful LangGraph Q&A coach
│   ├── question_generator.py          # Transcript-aware Q&A and live-probe generation
│   ├── corpus_generator.py            # 1,000 transcript corpus generator with queries
│   └── evaluation.py                  # Evaluation harness (Hit Rate@3 >= 0.82)
├── analytics/
│   ├── __init__.py
│   ├── models.py                      # PostSessionReport Pydantic schemas
│   ├── posture_analytics.py           # PyTorch/NumPy stability & defect detector
│   ├── speech_analytics.py            # Cadence (WPM) & filler word frequency engine
│   └── session_aggregator.py          # Session report synthesizer with RAG tips
├── api/
│   ├── __init__.py
│   ├── app.py                         # FastAPI app factory & lifespan manager
│   ├── routes.py                      # REST endpoints for session lifecycles
│   ├── session_manager.py             # Thread-safe session state registry
│   └── websocket.py                   # WebSocket streaming router
├── frontend/
│   ├── index.html                     # Cyber-Dark Presentation AI web dashboard
│   ├── app.js                         # WebRTC camera, WebSockets, Canvas HUD, Chart.js
│   └── styles.css                     # Glassmorphic panels & SLA pulse badges
├── scripts/
│   └── benchmark_pose_webcam.py       # Real webcam FPS and latency measurement
├── reports/
│   └── sample_session_report.json     # Validated sample output JSON
├── eval/
│   ├── corpus.jsonl                   # Grounded slide/notes passages
│   ├── retrieval_eval.jsonl           # Passage-grounded retrieval queries
│   ├── qa_dataset.jsonl               # Grounded Q&A questions and reference points
│   ├── qa_human_labels.jsonl          # Hand-scoring calibration templates
│   ├── run_retrieval_eval.py          # BM25/dense/hybrid one-command benchmark
│   └── run_judge_eval.py              # Human/LLM agreement and disagreement report
├── docs/
│   ├── architecture.md                # System design & ASCII data-flow diagrams
│   ├── api_spec.md                    # REST API & WebSocket specifications
│   ├── posture_math.md                # Mathematical formulations & tensor equations
│   └── rag_benchmark.md               # RAG evaluation benchmark report
└── tests/
    ├── __init__.py
    ├── test_video_pipeline.py         # Video pipeline tests
    ├── test_rag_engine.py             # RAG and grounded coach tests
    ├── test_analytics.py              # Analytics engine tests
    ├── test_api.py                    # REST, LangGraph, and WebSocket integration tests
    └── test_question_generator.py     # Transcript, RAG, provider, REST & WS Q&A tests
```

---

## Quickstart Guide

### 1. Installation
Clone the repository and install dependencies:
```bash
cd presentation_ai
pip install -r requirements.txt
```

### 2. Execute Automated Tests
Run the test suite:
```bash
python -m pytest tests -v
```

### 3. Benchmark Retrieval and Judge Calibration

```bash
python eval/run_retrieval_eval.py --corpus-mode eval_only
python eval/run_retrieval_eval.py --require-bge --json-out eval/results.json
python eval/run_judge_eval.py
```

The judge report compares exact and 4-band agreement only for rows containing both human and LLM scores. The supplied human-label file is a calibration template and must be hand-scored before it is used as evidence.

### 4. Launch the Server & Web Dashboard
Start the FastAPI server:
```bash
python -m uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

Open your browser to:
```
http://localhost:8000
```

1. Click **"Start Session"** to begin real-time posture tracking and speech coaching.
2. Watch live HUD feedback: shoulder alignment line, spine vector, latency-budget comparison, measured FPS, and WPM meter.
3. Click **"End & Analyze"** to inspect your 5-axis Radar chart and RAG coaching advice.
4. In the report, click **"Generate Audience Questions"** to practice answering transcript-aware evaluator questions. During a live session, click **"Ask me a live question"** for an immediate probe.

To enable an external LLM provider, set `GEMINI_API_KEY` or `OPENAI_API_KEY` before starting the server. Provider selection and optional model/base URL settings are documented in [Module 5](#module-5-interactive-qa-and-live-probes). Without a key, the offline generator remains available.
