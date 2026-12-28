# Offline RAG Pipeline: Technical Architecture & Benchmark Report

## 1. Executive Summary

> [!IMPORTANT]
> Previous revisions of this report cited **domain-level overlap** metrics (`Hit Rate@3 = 0.850 / 0.998`) under the label `bge-large-en`, even when `sentence-transformers` fell back silently to deterministic hash vectors (`EMBEDDING_BACKEND=hash_fallback`). Those numbers have been retracted because matching any document from the same coaching domain allowed a hash fallback to mask poor passage-level retrieval.

### Measured Grounded Run (2026-12-28)

Running `python eval/run_retrieval_eval.py --corpus-mode eval_only --ef-search 32` loaded the real `eval/corpus.jsonl` passages and measured:

| Variant | Recall@3 | MRR@3 | Chunk-1 R@3 | p50 |
| :--- | ---: | ---: | ---: | ---: |
| BM25 | 0.950 | 0.829 | 3/4 | 0.13 ms |
| Hash fallback control | 0.350 | 0.200 | 1/4 | 0.23 ms |
| Hybrid RRF (BM25 + hash control) | 0.825 | 0.613 | 3/4 | 0.35 ms |
| FAISS HNSW + BGE-large-en | 0.975 | 0.933 | 4/4 | 265.71 ms |
| Hybrid RRF (BM25 + BGE-large-en) | 0.975 | 0.925 | 4/4 | 264.90 ms |

These are real model measurements on this machine. The dense p50 is first-load/model-runtime dependent; it is not a latency guarantee.

The benchmark has been rebuilt around:
1. A passage-grounded evaluation set: [`eval/corpus.jsonl`](../eval/corpus.jsonl) (36 unique presentation coaching documents chunked into **40 passages** at 256/32 tokens, including 4 multi-chunk docs) and [`eval/retrieval_eval.jsonl`](../eval/retrieval_eval.jsonl) (**46 paraphrased queries**: 40 in-scope including 4 `chunk_1`-specific targets, 2 ambiguous, and 4 out-of-scope).
2. A comparison runner: [`scripts/eval_retrieval.py`](../scripts/eval_retrieval.py) comparing **BM25 (Okapi)**, **`hash_fallback`** (explicit control), reciprocal-rank-fusion **hybrid retrieval**, and **FAISS HNSW (`M=16`, `BAAI/bge-large-en-v1.5`, L2-normalized)** across `efSearch` values `{32, 64, 128}`.
3. Strict backend provenance: if `sentence-transformers` / `bge-large-en` fails to load, the engine logs `EMBEDDING_BACKEND=hash_fallback` explicitly and refuses to label fallback runs as `bge-large-en` or mark the retrieval SLA as met.

---

## 2. Measured Baseline Results (`combined_1000` Corpus: 1,040 Chunks)

Corpus: 40 unique grounded chunks from `eval/corpus.jsonl` + 1,000 distractor chunks from `TranscriptCorpusGenerator.generate_corpus(count=1000, seed=42)`.

Command:
```bash
python eval/run_retrieval_eval.py --corpus-mode combined_1000 --ef-search 32 64 128
```

| Variant | `EMBEDDING_BACKEND` | `INDEX_BACKEND` | `efSearch` | Recall@1 | Recall@3 | MRR@3 | Chunk-1 R@3 | Domain Hit@3 (diag) | OOS max top-1 | p50 (ms) | p95 (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Okapi) | `none_lexical` | `bm25_inverted` | — | 0.750 | 0.900 | 0.817 | 3/4 | 0.925 | 13.878 | 2.40 | 3.35 |
| Hash fallback (control) | `hash_fallback` | `fallback_bruteforce_pure_python` | — | 0.100 | 0.225 | 0.150 | 1/4 | 0.600 | 0.085 | 9.97 | 13.10 |
| FAISS HNSW M=16 (`BAAI/bge-large-en-v1.5`) | `hash_fallback` (not run) | `fallback_bruteforce` | 32 / 64 / 128 | **N/A** | **N/A** | **N/A** | **N/A** | **N/A** | **N/A** | **N/A** | **N/A** |

### Why Domain Overlap Masked Failures
* On `combined_1000`, `hash_fallback` scores only **0.225 passage-level Recall@3** (`MRR@3 = 0.150`), confirming the new eval set cannot be gamed by SHA-256 hashing.
* On the very same run, `hash_fallback` scores **0.600 Domain Hit@3** — a **+0.375 artificial inflation** caused purely by counting any chunk in the same broad domain as a hit.
* **Out-of-scope drift** (4 unrelated queries covering Kubernetes, sourdough baking, plumbing, and taxes): BM25 still returns scores up to `13.878` on accidental token collisions (`readiness`, `feet`, `home office`). Run `scripts/eval_retrieval.py --require-bge` in an environment with `faiss-cpu`, `numpy`, and `sentence-transformers` to measure cosine-similarity drift and `efSearch` latency/recall for real `BAAI/bge-large-en-v1.5` embeddings.

### `eval_only` Corpus Reference (40 Unique Chunks, No Distractors)

| Variant | `EMBEDDING_BACKEND` | `INDEX_BACKEND` | Recall@1 | Recall@3 | MRR@3 | Chunk-1 R@3 | Domain Hit@3 (diag) | p50 (ms) | p95 (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Okapi) | `none_lexical` | `bm25_inverted` | 0.725 | 0.950 | 0.829 | 3/4 | 0.950 | 0.10 | 0.12 |
| Hash fallback (control) | `hash_fallback` | `fallback_bruteforce_pure_python` | 0.100 | 0.350 | 0.200 | 1/4 | 0.625 | 0.34 | 0.43 |

---

## 3. Running the Full `bge-large-en` Benchmark (CI Guard)

In an environment with `numpy`, `faiss-cpu`, and `sentence-transformers` installed (and access to `BAAI/bge-large-en-v1.5`):

```bash
python scripts/eval_retrieval.py \
  --corpus-mode combined_1000 \
  --ef-search 32 64 128 \
  --require-bge \
  --json-out eval/results.json \
  --markdown-out eval/results.md
```

* `--require-bge` / `--fail-on-fallback` exits with code `2` if either `sentence-transformers` / `BAAI/bge-large-en-v1.5` or `faiss` fails to load, preventing CI from passing or labeling a fallback run as `bge-large-en`.

---

## 4. Architecture Notes

* **Chunking:** 256-token sliding window with 32-token overlap (`rag_engine/chunker.py`). Four documents in `eval/corpus.jsonl` exceed 256 tokens (`coach_002`, `coach_007`, `coach_013`, `coach_021`), allowing exact `chunk_1` grounding tests.
* **Vector Index:** `faiss.IndexHNSWFlat(1024, M=16, faiss.METRIC_INNER_PRODUCT)` with `efConstruction=64` and L2-normalized vectors so inner product equals cosine similarity.
* **Backend Provenance:** `BGEEmbedder` and `FAISSHNSWIndexer` (`rag_engine/indexer.py`) record `embedding_backend`, `effective_model_label`, `index_backend`, and `is_fallback` both at runtime and in `index_manifest.json` on `save()`.
* **Harness:** [`rag_engine/evaluation.py`](../rag_engine/evaluation.py) scores passage-level `recall_at_1`, `recall_at_3`, and `mrr_at_3` strictly on `chunk_id` / `doc_id`, reports `domain_hit_rate_at_3` separately, and marks `sla_status = "UNVERIFIED_FALLBACK"` whenever `embedding_is_fallback` is `True`.
