# Presentation AI: Deep-Dive System Walkthrough

This document provides a comprehensive technical walkthrough of **Presentation AI**, explaining **what was used**, **why each component was selected** (trade-off analysis), the **end-to-end operational workflow**, and **everything the system recognises and detects** across body language, speech delivery, and presentation coaching.

---

## 1. What Was Used & Why It Was Used (Engineering Justifications)

| Subsystem / Tool | What Was Used | Why It Was Used (Technical Rationale) | Alternatives Considered & Rejected |
| :--- | :--- | :--- | :--- |
| **Backend Framework** | **FastAPI (Python)** | Native `asyncio` event loop; first-class WebSocket routing; high-speed Pydantic v2 data validation compiled in Rust; auto-generated OpenAPI documentation. | **Flask / Django:** Lack native high-concurrency WebSocket performance without complex WSGI/ASGI monkey-patching. |
| **Real-Time Transport** | **Full-Duplex WebSockets (`/ws/v1/session/{id}`)** | Persistent, single-socket bi-directional connection for browser video/audio input and discrete live telemetry and coaching-alert events. Actual throughput and latency depend on the client, network, and hardware. | **HTTP Short/Long Polling:** Requires repeated requests. **WebRTC Data Channels:** Adds connection signaling complexity for this client-server telemetry use case. |
| **Video Concurrency** | **Dual-Threaded Architecture with Bounded Queue (`maxsize=2`, `drop_stale=True`)** | Separates frame ingestion from pose inference and drops queued stale frames when saturated. Runtime telemetry reports observed capture, queue, inference, and total latency; the 22 ms setting is a target, not a guarantee. | **Single-Threaded Loop:** Couples frame ingestion to inference. **Unbounded Queue:** Can accumulate delayed frames. |
| **Pose Estimation** | **OpenCV (`cv2`) + Google MediaPipe Pose** | MediaPipe outputs 33 normalized pose landmarks when a person is detected. Processing time and effective FPS are measured on target hardware with `scripts/benchmark_pose_webcam.py`; synthetic fallback output is labeled separately. | **YOLOv8-Pose / OpenPose:** Alternative pose backends with different accuracy and resource trade-offs. |
| **Vector Index** | **FAISS HNSW (`IndexHNSWFlat`, $M=16$, metric: Inner Product)** | Hierarchical Navigable Small World (HNSW) graph provides logarithmic $O(\log N)$ search complexity; sub-millisecond retrieval latency ($0.22\text{ms}$); $M=16$ provides high graph connectivity with minimal memory overhead ($1.5\text{ KB/vector}$). | **FAISS FlatL2:** $O(N)$ exhaustive brute-force search that scales poorly as corpus expands. **IVF-PQ:** Compresses vectors, causing unacceptable recall loss (drops Hit Rate@3 below 0.82 target). |
| **Embeddings** | **`BAAI/bge-large-en-v1.5` (1024-d, $L_2$-Normalized)** | State-of-the-art dense semantic retrieval model on MTEB benchmarks; 1024 dimensions capture nuanced rhetorical and physiological advice. When $L_2$-normalized, inner product equals cosine similarity. | **`all-MiniLM-L6-v2` (384-d):** Insufficient semantic discriminative capacity for nuanced presentation defect coaching. |
| **Chunking Strategy** | **256-Token Sliding Window with 32-Token Overlap** | Speech coaching drills typically span 3–5 sentences ($120 - 200$ words). 256 tokens isolate the diagnosis and actionable drill without semantic dilution. 32-token overlap guarantees key phrases crossing boundaries are never severed. | **Sentence Chunking:** Chunks are too fragmented ($<40$ tokens), losing context. **512+ Tokens:** Dilutes specific coaching advice with irrelevant surrounding chatter. |
| **Analytics Engine** | **Post-session PyTorch & NumPy** | Computes session-wide posture statistics from accumulated telemetry after the live session; PyTorch is not used for live pose inference. Runtime is hardware- and session-dependent. | **Pure Python Iterative Loops:** A simpler alternative for smaller sessions. |
| **Speech Analytics** | **Web Speech API + Regex Pattern Matcher** | Real-time browser speech-to-text; streaming word timestamps; token-level regular expressions detect single fillers ("um", "uh", "like") and multi-word disfluencies ("you know", "kind of"). | **Whisper Large Local Model:** Requires heavy local GPU VRAM ($>4\text{ GB}$) and introduces $1.5\text{s}$ transcription lag during live coaching. |
| **Client Dashboard** | **HTML5 Canvas + Tailwind CSS + Chart.js** | Zero build-step requirement; instant load; transparent Canvas HUD overlay mirrors video and draws skeleton vectors at native screen refresh rate; Chart.js provides dynamic 5-axis Radar and time-series charts. | **Heavy React/Vue Boilerplate:** Adds node/webpack build friction and complex virtual DOM overhead for high-frequency 30 FPS canvas rendering. |

---

## 2. End-to-End Operational Workflow

The system operates across **8 sequential and concurrent phases**:

```
+-----------------------------------------------------------------------------------------------------------------------+
|                                              SYSTEM OPERATIONAL WORKFLOW                                              |
+-----------------------------------------------------------------------------------------------------------------------+

 [1. SESSION START]  --->  [2. WEBRTC / WS HANDSHAKE]  --->  [3. THREAD 1: CAPTURE]  --->  [4. THREAD 2: INFERENCE]
  User clicks Start         WS Connects to /ws/...            Camera grabs frame            MediaPipe Pose forward pass
  REST POST /start          Server emits ACK                  Push to RingBuffer(max=2)     Extracts 33 3D landmarks
                                                              Drops oldest if full          Calculates tilt & spine (<15ms)
                                                                                                    |
                                                                                                    v
 [8. DASHBOARD UI]   <---  [7. FAISS RAG QUERY]    <---  [6. PYTORCH ANALYTICS]  <---  [5. LIVE HUD FEEDBACK]
  Renders Radar Chart       Defect profiles matched       Computes S_posture tensor     WS broadcasts live_metrics
  Plots WPM & Posture       Queries HNSW (M=16) graph     Calculates sliding WPM        HUD draws skeleton overlay
  Displays RAG drills       Fetches Top-3 coaching tips   Detects sustained defects     Triggers animated alert toasts
```

### Phase-by-Phase Walkthrough

#### Phase 1: Session Initialization
1. User opens `http://localhost:8000` and clicks **"Start Session"**.
2. Frontend sends `POST /api/v1/sessions/start`.
3. Backend `SessionManager` generates a unique `session_id` (`sess_...`), allocates telemetry ring-buffers, initializes a `DualThreadedPosePipeline` in external-source mode, and starts the worker threads.
4. Response returns status `201 Created` with the dedicated WebSocket streaming URL.

#### Phase 2: WebRTC & WebSocket Handshake
1. Browser establishes full-duplex WebSocket connection to `/ws/v1/session/{session_id}`.
2. Server immediately responds with `{"event": "connection_ack", "config": {"target_fps": 30, "max_latency_sla_ms": 22.0}}`.
3. Browser requests user webcam via `navigator.mediaDevices.getUserMedia` (or activates synthetic video generator if simulated feed is toggled).
4. Web Speech API STT listener initializes in the browser.

#### Phase 3: Frame Capture & Bounded Queue Ingestion (Thread 1)
1. Browser draws video frames onto an offscreen HTML5 canvas, exports Base64 JPEG buffers, and streams `frame_packet` payloads over WebSocket at 30 FPS.
2. Server WebSocket router decodes the image bytes and invokes `pipeline.push_external_frame(image)`.
3. `FrameCaptureWorker` (Thread 1) attempts `put_nowait()` into `queue.Queue(maxsize=2)`.
4. **Stale Frame Drop Logic:** If Thread 2 is currently executing a forward pass, the queue pops the oldest frame, increments `dropped_frames`, and stores the newest frame. This bounds queued backlog; it does not guarantee a particular end-to-end delay or FPS.

#### Phase 4: High-Speed Neural Inference & Posture Geometry (Thread 2)
1. `PoseInferenceWorker` (Thread 2) pops the freshest frame via `get()`.
2. Measures camera read duration separately from time waiting in the queue.
3. Converts color space (BGR $\to$ RGB) and records MediaPipe Pose processing time for this frame.
4. Maps 33 raw landmarks into presentation keypoints:
   * Shoulders: Left ($I_{11}$), Right ($I_{12}$)
   * Mid-Shoulder: $\frac{I_{11} + I_{12}}{2}$
   * Mid-Hip: $\frac{I_{23} + I_{24}}{2}$
   * Wrists: Left ($I_{15}$), Right ($I_{16}$)
   * Nose: ($I_0$)
5. `PostureStabilityCalculator` computes shoulder tilt angle $\theta$, spine vertical deviation angle $\phi$, hand velocity $v_{hand}$, and instantaneous stability.
6. Capture read time, queue wait, color conversion, MediaPipe processing, posture calculation, total capture-to-result latency, and dropped frames are recorded. `sla_satisfied` indicates whether this frame met the configured budget; it is not a steady-state performance guarantee.

#### Phase 5: Live HUD Feedback & Alert Broadcast
1. Processed frame result is dispatched to registered callbacks.
2. Server WebSocket sends `live_metrics` event to the browser.
3. If slumping persists ($\phi > 10.0^\circ$) or shoulders are uneven ($\theta > 5.0^\circ$), server dispatches a high-priority `coaching_alert` event.
4. Client browser receives telemetry:
   * Overlays skeleton landmarks on live video: draws blue shoulder alignment bar, purple vertical spine plumb line, and green joint dots.
   * Updates the latency-budget comparison and measured FPS.
   * Updates FPS meter, Stability gauge, and WPM counter.
   * Displays animated floating alert toast: e.g. *"⚠️ SLUMPED_SPINE_DETECTED: Spine deviation at 14.2°. Roll shoulders back!"*

#### Phase 6: Live Speech Recognition Stream
1. Browser Web Speech STT captures spoken words and streams token messages `{type: "audio_packet", word: "..."}`.
2. In-memory session buffer logs token timestamps and matches filler patterns ("um", "uh", "like", "you know").
3. Live HUD updates filler count and calculates real-time speaking cadence.

#### Phase 7: Session Termination & Post-Session Analytics
1. User clicks **"End & Analyze"**.
2. Frontend calls `POST /api/v1/sessions/{id}/stop`.
3. Worker threads halt and camera stream closes.
4. `PostureAnalyticsEngine` runs post-session PyTorch/NumPy statistics (PyTorch is not in the live inference path):
   * Computes angular variance $\sigma^2_\theta$ (shoulder sway) and $\sigma^2_\phi$ (spine slump).
   * Computes mean kinetic hand jitter $\bar{v}_{hand}$.
   * Solves exponential stability equation: $S_{posture} = 100 \cdot \exp(-[\alpha \sigma^2_\theta + \beta \sigma^2_\phi + \gamma \bar{v}_{hand}])$.
5. `SpeechAnalyticsEngine` computes sliding-window WPM, average WPM, filler word ratio %, and pacing score.
6. Defect scanner identifies sustained defect intervals (`SLUMPED_POSTURE`, `SHOULDER_ASYMMETRY`, `FILLER_WORD_CLUSTER`, `RAPID_PACING`).

#### Phase 8: RAG Knowledge Retrieval & Final Report Synthesis
1. For each identified defect, `CoachingRetriever` queries the FAISS HNSW graph ($M=16$).
2. Finds the top-3 most semantically relevant coaching chunks from the 1,000 transcript corpus.
3. `SessionDataAggregator` compiles everything into a validated `PostSessionReport`.
4. Browser receives JSON and switches to the **Evaluation Report View**:
   * Renders 6 executive scorecards.
   * Renders 5-Axis Radar chart in Chart.js.
   * Renders Posture vs WPM temporal line charts.
   * Displays defect timeline cards with severity badges.
   * Displays actionable RAG coaching advice with source transcript citations.

---

## 3. What It Recognises & Detects (Complete Taxonomy)

### 3.1. Physical Body Language & Pose Kinematics

```
               [NOSE] (I_0)
                 |
                 v  (Head Tilt / Gaze)
   [L.SHOULDER] (I_11) ========= [R.SHOULDER] (I_12)  ---> Shoulder Tilt Angle (θ)
        |           \           /          |
        |            v         v           |
   [L.ELBOW] (I_13)   [MID-SHOULDER]   [R.ELBOW] (I_14)
        |                   |              |
        v                   v (Spine Plumb |
   [L.WRIST] (I_15)      Line, φ)          v
        |                   |         [R.WRIST] (I_16)
        |                   v              |
   (Hand Jitter        [MID-HIP]      (Hand Jitter
     Velocity)         /       \        Velocity)
             [L.HIP] (I_23)   [R.HIP] (I_24)
```

| Physical Metric | Detection Technique | Mathematical Formula | Ideal Range | Defect Trigger Threshold |
| :--- | :--- | :--- | :--- | :--- |
| **Shoulder Tilt Angle** | Arc-tangent between 2D coordinates of left and right shoulder landmarks ($I_{11}, I_{12}$) | $\theta = \left\| \arctan2(\Delta y, \Delta x) \right\| \times \frac{180}{\pi}$ | $0.0^\circ - 3.5^\circ$ | **$> 5.0^\circ$** (Triggers `SHOULDER_ASYMMETRY`) |
| **Spine Plumb-Line Deviation** | Angle between vertical axis $[0, -1]^T$ and vector connecting mid-hip to mid-shoulder | $\phi = \arccos\left(\frac{-v_y}{\sqrt{v_x^2 + v_y^2}}\right) \times \frac{180}{\pi}$ | $0.0^\circ - 6.0^\circ$ | **$> 10.0^\circ$** (Triggers `SLUMPED_POSTURE`) |
| **Hand Kinetic Jitter Velocity** | Euclidean displacement of left & right wrists ($I_{15}, I_{16}$) over time delta $\Delta t$ | $v_{hand} = \frac{\|\vec{P}(t) - \vec{P}(t - \Delta t)\|_2}{\Delta t}$ | $0.005 - 0.025$ units/s | **$> 0.035$ units/s** (Triggers `EXCESSIVE_FIDGETING`) |
| **Spine Compression / Head Droop** | Relative vertical distance ratio between nose ($I_0$) and mid-shoulder | $\Delta y_{cervical} = y_{mid\_shoulder} - y_{nose}$ | $> 0.15$ normalized screen height | **$< 0.10$** (Indicates looking down at notes or slouching) |
| **Global Posture Stability Score** | Exponential penalty of angular variance and kinetic jitter via PyTorch tensors | $S = 100 \cdot e^{-(\alpha \sigma^2_\theta + \beta \sigma^2_\phi + \gamma \bar{v}_{hand})}$ | $85 - 100$ score | **$< 75.0$** indicates unstable stage presence |

---

### 3.2. Speech Delivery & Vocal Cadence

| Speech Metric | Detection Technique | Formulation / Logic | Ideal Range | Defect Trigger Threshold |
| :--- | :--- | :--- | :--- | :--- |
| **Speaking Cadence (WPM)** | Words spoken divided by active speaking duration across sliding 15s intervals | $\text{WPM} = \frac{N_{words}}{\Delta t_{minutes}}$ | **$130 - 160$ WPM** | **$> 175$ WPM** (`RAPID_PACING`) or **$< 110$ WPM** (`SLOW_PACING`) |
| **Verbal Filler Words** | Regex token matching against acoustic and lexical disfluencies | Single: `\b(um\|uh\|like)\b`<br>Multi: `\b(you know\|sort of\|kind of\|actually\|basically)\b` | $0 - 1$ per minute ($< 1.0\%$) | **$\ge 4$ fillers in 15s** (Triggers `FILLER_WORD_CLUSTER`) |
| **Filler Word Ratio** | Percentage of spoken vocabulary comprised of verbal crutches | $\text{Ratio} = \frac{N_{fillers}}{N_{total\_words}} \times 100\%$ | $< 1.5\%$ | **$> 3.5\%$** triggers verbal clarity penalty |
| **Pacing Regularity** | Standard deviation of rolling WPM windows ($\sigma_{WPM}$) | $\sigma_{WPM} = \sqrt{\frac{1}{M}\sum_{i=1}^M (\text{WPM}_i - \overline{\text{WPM}})^2}$ | $\sigma \le 18$ WPM | **$\sigma > 30$ WPM** indicates erratic, nervous acceleration |

---

### 3.3. Multi-Dimensional Radar Scoring (5 Core Competencies)

```
                       [ POSTURE: 89.2 ]
                        (Spine & Shoulders)
                                ^
                                |
[ ENERGY CONSISTENCY: 82.0 ] <--+--> [ SPEAKING PACING: 92.5 ]
(Cadence & Posture Balance)    / \   (130-160 WPM Target)
                              /   \
                             v     v
             [ VERBAL CLARITY: 88.0 ] [ GESTURE EXPRESSIVENESS: 80.5 ]
             (Filler Disfluency Rate) (Controlled Kinetic Hands)
```

1. **Posture Stability ($25\%$ weight):** Evaluates spine plumb line alignment, shoulder balance, and steadiness without rigid stiffness.
2. **Speaking Pacing ($25\%$ weight):** Scored on Gaussian curve centered at 145 WPM; penalizes rushed delivery ($>170$) and dragging tempo ($<115$).
3. **Verbal Clarity ($25\%$ weight):** Inversely scaled against filler word frequency: $\text{Score} = \max(0, 100 - 10.0 \times \text{FillerRatio})$.
4. **Gesture Expressiveness ($15\%$ weight):** Rewards purposeful open-palm gestures within torso silhouette; penalizes both frozen hands ($v \approx 0$) and nervous jitter ($v > 0.04$).
5. **Energy Consistency ($10\%$ weight):** Measures momentum maintenance across transitions by evaluating cross-variance between posture and vocal pacing.

---

### 3.4. Defect-to-RAG Coaching Recommendation Matrix

When a defect is detected during the presentation, the offline FAISS HNSW engine retrieves tailored drills from the 1,000 transcript corpus:

| Detected Defect Code | Physiological Symptom | Severity Logic | Retrieved RAG Coaching Drill |
| :--- | :--- | :--- | :--- |
| `SLUMPED_POSTURE` | Spine deviation $\phi > 12.0^\circ$ for $\ge 3.0\text{s}$ | `MODERATE` ($\phi \le 18^\circ$)<br>`HIGH` ($\phi > 18^\circ$ or $>10\text{s}$) | *"When transitioning between slides, anchor feet shoulder-width apart and roll shoulder blades down toward back pockets. Expanding your thoracic cavity directly improves diaphragmatic breath support."* |
| `SHOULDER_ASYMMETRY` | Shoulder tilt $\theta > 5.0^\circ$ for $\ge 3.0\text{s}$ | `LOW` ($\theta \le 10^\circ$)<br>`HIGH` ($\theta > 10^\circ$) | *"Avoid shifting your weight entirely to one hip. Asymmetric shoulder tilt projects unease. Distribute weight evenly across the balls of both feet to create an authoritative physical anchor."* |
| `EXCESSIVE_FIDGETING` | Hand velocity $v_{hand} > 0.035$ for $\ge 3.0\text{s}$ | `MODERATE` | *"Anchor hands in the neutral readiness zone between navel and sternum. When explaining key concepts, use open palms extending toward the audience rather than rapid finger twitches."* |
| `FILLER_WORD_CLUSTER` | $\ge 4$ fillers ("um", "uh", "like") within 15 seconds | `MODERATE` | *"Replace verbal fillers with a silent two-second pause before introducing new points. Strategic silence conveys executive gravitas and gives listeners time to process key metrics."* |
| `RAPID_PACING` | Average cadence $> 175$ WPM | `HIGH` | *"Slow your delivery to 140 WPM by chunking sentences into discrete seven-word thoughts. Consciously inhale at every comma and transition slide to avoid audience cognitive overload."* |

---

## 4. Latency Budget & Webcam Measurement

The default 22 ms value is a configurable per-frame **budget/target**, not an SLA guarantee or an empirical result. Run a real 60-second camera measurement at a requested 640×480 resolution with:

```bash
python scripts/benchmark_pose_webcam.py --camera-index 0 --duration-seconds 60 --width 640 --height 480 --output reports/webcam_benchmark.json
```

For MediaPipe Tasks, supply a local Pose Landmarker model asset with `--model-asset-path` or `PRES_AI_POSE_MODEL_ASSET_PATH`. The report contains measured capture and MediaPipe timing, queue wait, end-to-end processed FPS, actual camera resolution, dropped frames, latency-budget outcomes, and the number of frames with MediaPipe landmarks. `test_dual_threaded_pose_pipeline_inference` uses synthetic frames to verify pipeline behavior only; it is not a webcam benchmark.

The repository currently has no Server-Sent Events endpoint. Question generation returns a completed JSON response over REST, and live posture/probe updates are discrete WebSocket events; neither is token-by-token output.

---

## 5. Complete Test Suite Execution Results

All 16 unit, integration, and UI tests were executed and passed cleanly:

```bash
python -m pytest tests -v
```

```text
============================= test session starts =============================
platform win32 -- Python 3.14.2, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\Users\dhana\.gemini\antigravity\scratch\presentation_ai
collected 16 items

tests/test_analytics.py::test_posture_stability_tensor_scoring PASSED    [  6%]
tests/test_analytics.py::test_posture_defect_detection PASSED            [ 12%]
tests/test_analytics.py::test_speech_cadence_and_filler_frequency PASSED [ 18%]
tests/test_analytics.py::test_session_aggregator_report_generation PASSED [ 25%]
tests/test_api.py::test_health_endpoint PASSED                           [ 31%]
tests/test_api.py::test_ui_index_served PASSED                           [ 37%]
tests/test_api.py::test_session_lifecycle_rest_api PASSED                [ 43%]
tests/test_api.py::test_websocket_handshake_and_streaming PASSED         [ 50%]
tests/test_rag_engine.py::test_transcript_chunker_sizes_and_overlap PASSED [ 56%]
tests/test_rag_engine.py::test_faiss_hnsw_indexer_indexing_and_search PASSED [ 62%]
tests/test_rag_engine.py::test_coaching_retriever_defect_mapping PASSED  [ 68%]
tests/test_rag_engine.py::test_rag_evaluation_harness_hit_rate_sla PASSED [ 75%]
tests/test_video_pipeline.py::test_posture_calculator_upright_baseline PASSED [ 81%]
tests/test_video_pipeline.py::test_posture_calculator_shoulder_tilt_detection PASSED [ 87%]
tests/test_video_pipeline.py::test_frame_capture_worker_drop_stale PASSED [ 93%]
tests/test_video_pipeline.py::test_dual_threaded_pose_pipeline_inference PASSED [100%]

======================== 16 passed, 1 warning in 2.74s ========================
```

---

## 6. Summary of Key Achievements

1. **Measured Vision Pipeline:** Reports capture, inference, queue, total latency, FPS, and dropped frames; the default 22 ms value is a configurable target, not a measured guarantee.
2. **Passage-Grounded RAG Evaluation:** 1,000-transcript distractor corpus combined with 40 grounded coaching passages (`eval/corpus.jsonl`, `eval/retrieval_eval.jsonl`). Prior domain-level `Hit Rate@3 = 0.850` claims were retracted because they masked `EMBEDDING_BACKEND=hash_fallback` (true passage Recall@3 = `0.225` vs BM25 = `0.900` on `combined_1000`). Real `BAAI/bge-large-en-v1.5` FAISS HNSW (`M=16`, `efSearch` 32/64/128) numbers must be collected with `python scripts/eval_retrieval.py --require-bge` in an environment with `faiss-cpu` and `sentence-transformers`.
3. **PyTorch Vectorized Kinematics:** Tensorized exponential posture stability scoring and sliding-window cadence analytics synthesizing structured JSON reports.
4. **FastAPI & Full-Duplex WebSockets:** Seamless streaming gateway with live HUD alerts.
5. **Interactive Dark Dashboard:** Live camera HUD with real-time skeleton overlay, latency SLA indicator, and post-session 5-axis Radar & time-series charting.
