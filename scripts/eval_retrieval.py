#!/usr/bin/env python3
"""Passage-grounded retrieval benchmark comparing BM25, hash fallback, and FAISS HNSW (bge-large-en).

Prevents silent metric masking:
- Evaluates exact passage-level Recall@3 and MRR@3 (chunk_id / doc_id), never domain overlap.
- Separately prints domain_hit_rate@3 to expose how domain-level scoring inflated fallback runs.
- Evaluates ambiguous and out-of-scope queries to surface dense retrieval drift.
- Logs ``EMBEDDING_BACKEND=hash_fallback`` loudly whenever sentence-transformers / bge-large-en
  cannot be loaded, and never labels fallback runs as ``bge-large-en`` in console, JSON, or
  Markdown output.

Usage:
    python scripts/eval_retrieval.py
    python scripts/eval_retrieval.py --corpus-mode eval_only --ef-search 32 64 128
    python scripts/eval_retrieval.py --require-bge --json-out eval/results.json --markdown-out eval/results.md
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import logging
import math
from pathlib import Path
import re
import sys
import time
import types
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Load chunker and corpus_generator without forcing rag_engine/__init__ (which imports numpy)
def _load_lightweight_rag_modules():
    try:
        from rag_engine.chunker import TranscriptChunk, TranscriptChunker, TranscriptDocument
        from rag_engine.corpus_generator import TranscriptCorpusGenerator
        return TranscriptChunk, TranscriptChunker, TranscriptDocument, TranscriptCorpusGenerator
    except ModuleNotFoundError:
        rag_dir = REPO_ROOT / "rag_engine"
        pkg = types.ModuleType("rag_engine_light")
        pkg.__path__ = [str(rag_dir)]
        sys.modules["rag_engine_light"] = pkg

        def _load(name: str):
            spec = importlib.util.spec_from_file_location(
                f"rag_engine_light.{name}", rag_dir / f"{name}.py"
            )
            mod = importlib.util.module_from_spec(spec)
            sys.modules[f"rag_engine_light.{name}"] = mod
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            return mod

        chunker_mod = _load("chunker")
        corpus_mod = _load("corpus_generator")
        return (
            chunker_mod.TranscriptChunk,
            chunker_mod.TranscriptChunker,
            chunker_mod.TranscriptDocument,
            corpus_mod.TranscriptCorpusGenerator,
        )


TranscriptChunk, TranscriptChunker, TranscriptDocument, TranscriptCorpusGenerator = (
    _load_lightweight_rag_modules()
)

try:
    import numpy as np
except ImportError:
    np = None

try:
    import faiss
except ImportError:
    faiss = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("eval_retrieval")

DEFAULT_MODEL = "BAAI/bge-large-en-v1.5"
DEFAULT_CORPUS_PATH = REPO_ROOT / "eval" / "corpus.jsonl"
DEFAULT_EVAL_PATH = REPO_ROOT / "eval" / "retrieval_eval.jsonl"

# Same stopwords & tokenization rules as BGEEmbedder._deterministic_vector
HASH_STOPWORDS = {
    "the", "a", "an", "is", "of", "and", "in", "to", "for", "with", "on", "at", "from",
    "by", "this", "that", "it", "as", "are", "was", "be", "or", "how", "what", "do",
    "does", "can", "should", "i", "you", "your", "my", "we", "our", "best", "way", "when",
    "presentation", "presentations", "speech", "speeches", "speaking", "speaker", "speakers",
    "coaching", "session", "module", "keynote", "drills", "practice", "remember",
}

BM25_STOPWORDS = {
    "the", "a", "an", "is", "of", "and", "in", "to", "for", "with", "on", "at", "from",
    "by", "this", "that", "it", "as", "are", "was", "be", "or", "do", "does", "my", "your",
    "i", "you", "we", "our", "can", "should", "will", "would", "could", "there", "their",
    "they", "them", "its", "if", "so", "than", "then", "also", "very", "just",
}


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(ordered[lo])
    frac = idx - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def load_eval_corpus(corpus_path: Path) -> List[Any]:
    docs = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            docs.append(
                TranscriptDocument(
                    transcript_id=row["doc_id"],
                    title=row["title"],
                    speaker=row["speaker"],
                    topic=row["topic"],
                    content=row["content"],
                    metadata={
                        "domain_index": row.get("domain_index"),
                        "source": "eval_corpus",
                    },
                )
            )
    if not docs:
        raise ValueError(f"No documents loaded from {corpus_path}")
    return docs


def load_eval_queries(eval_path: Path) -> List[Dict[str, Any]]:
    queries = []
    with eval_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            if "query_id" not in row or "query" not in row or "query_type" not in row:
                raise ValueError(f"Invalid query entry at {eval_path}:{line_no}")
            queries.append(row)
    if not queries:
        raise ValueError(f"No queries loaded from {eval_path}")
    return queries


def build_corpus_chunks(
    corpus_path: Path,
    corpus_mode: str,
    chunk_size: int = 256,
    chunk_overlap: int = 32,
    background_count: int = 1000,
) -> List[Any]:
    chunker = TranscriptChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs = load_eval_corpus(corpus_path)
    if corpus_mode == "combined_1000":
        bg_docs, _ = TranscriptCorpusGenerator.generate_corpus(count=background_count, seed=42)
        docs.extend(bg_docs)
    return chunker.chunk_corpus(docs)


def chunk_index_text(chunk: Any) -> str:
    return f"Topic: {chunk.metadata.get('topic', '')}. {chunk.text}"


# ---------------------------------------------------------------------------
# Variant 1: BM25Okapi lexical baseline (pure Python, zero external deps)
# ---------------------------------------------------------------------------
class BM25Retriever:
    """Standard Okapi BM25 lexical baseline (k1=1.5, b=0.75)."""

    def __init__(self, chunks: List[Any], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [self._tokenize(chunk_index_text(c)) for c in chunks]
        self.doc_tfs = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avgdl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 0.0
        self.n_docs = len(chunks)

        df: Counter[str] = Counter()
        for tf in self.doc_tfs:
            for term in tf:
                df[term] += 1
        self.idf = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        words = re.findall(r"\b\w+\b", text.lower())
        return [w for w in words if w not in BM25_STOPWORDS and (len(w) > 1 or w.isdigit())]

    def search(self, query: str, top_k: int = 3) -> List[Tuple[Any, float]]:
        q_tokens = self._tokenize(query)
        scores: List[Tuple[float, int]] = []
        for idx, tf in enumerate(self.doc_tfs):
            dl = self.doc_lens[idx]
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl)) if self.avgdl > 0 else self.k1
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                score += idf * ((freq * (self.k1 + 1.0)) / (freq + denom_norm))
            scores.append((score, idx))
        scores.sort(key=lambda item: item[0], reverse=True)
        return [(self.chunks[idx], float(score)) for score, idx in scores[:top_k]]


# ---------------------------------------------------------------------------
# Variant 2: Hash fallback (mirrors BGEEmbedder._deterministic_vector exactly)
# ---------------------------------------------------------------------------
def _sparse_hash_vector(text: str, dimension: int = 1024) -> Dict[int, float]:
    words = [w.lower() for w in re.findall(r"\b\w+\b", text)]
    content_words = [w for w in words if w not in HASH_STOPWORDS and (len(w) > 2 or w in {"um", "uh"})]
    vec: Dict[int, float] = {}

    def project(token: str, weight: float) -> None:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx1 = int.from_bytes(digest[:4], "big") % dimension
        idx2 = int.from_bytes(digest[4:8], "big") % dimension
        sign1 = 1.0 if digest[8] % 2 == 0 else -1.0
        sign2 = 1.0 if digest[9] % 2 == 0 else -1.0
        vec[idx1] = vec.get(idx1, 0.0) + weight * sign1
        vec[idx2] = vec.get(idx2, 0.0) + (weight * 0.5) * sign2

    for w in content_words:
        project(w, 1.0)
    for i in range(len(content_words) - 1):
        project(f"{content_words[i]}_{content_words[i + 1]}", 1.8)
    for w in content_words:
        if len(w) >= 5:
            project(w[:5], 0.7)

    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm > 1e-8:
        for k in list(vec.keys()):
            vec[k] /= norm
    else:
        vec = {0: 1.0}
    return vec


class HashFallbackRetriever:
    """Explicit SHA-256 hash projection baseline (same algorithm as BGEEmbedder fallback)."""

    def __init__(self, chunks: List[Any], dimension: int = 1024):
        self.chunks = chunks
        self.dimension = dimension
        self.embedding_backend = "hash_fallback"
        self.effective_model_label = "hash_fallback"
        self.is_fallback = True
        logger.warning(
            "EMBEDDING_BACKEND=hash_fallback (explicit control baseline; "
            "NOT %s)",
            DEFAULT_MODEL,
        )

        if np is not None:
            from rag_engine.indexer import FAISSHNSWIndexer

            self._indexer = FAISSHNSWIndexer(
                dimension=dimension,
                m=16,
                ef_construction=64,
                ef_search=32,
                force_embedding_backend="hash_fallback",
            )
            self._indexer.add_chunks(chunks)
            self.index_backend = self._indexer.index_backend
            self._doc_vecs = None
        else:
            self._indexer = None
            self.index_backend = "fallback_bruteforce_pure_python"
            self._doc_vecs = [_sparse_hash_vector(chunk_index_text(c), dimension) for c in chunks]

    def search(self, query: str, top_k: int = 3) -> List[Tuple[Any, float]]:
        if self._indexer is not None:
            return self._indexer.search(query=query, top_k=top_k)

        q_vec = _sparse_hash_vector(query, self.dimension)
        q_items = list(q_vec.items())
        scores: List[Tuple[float, int]] = []
        for idx, d_vec in enumerate(self._doc_vecs):
            dot = 0.0
            for k, qv in q_items:
                dv = d_vec.get(k)
                if dv is not None:
                    dot += qv * dv
            scores.append((dot, idx))
        scores.sort(key=lambda item: item[0], reverse=True)
        return [(self.chunks[idx], float(score)) for score, idx in scores[:top_k]]


class HybridRRFRetriever:
    """Reciprocal-rank-fusion hybrid of BM25 and the selected dense retriever."""

    def __init__(
        self,
        lexical_retriever: BM25Retriever,
        dense_retriever: Any,
        rrf_k: int = 60,
    ):
        self.lexical_retriever = lexical_retriever
        self.dense_retriever = dense_retriever
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int = 3) -> List[Tuple[Any, float]]:
        lexical = self.lexical_retriever.search(query, top_k * 2)
        dense = self.dense_retriever.search(query, top_k * 2)
        scores: Dict[str, float] = {}
        chunks: Dict[str, Any] = {}
        for rank, (chunk, _score) in enumerate(lexical, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
            chunks[chunk.chunk_id] = chunk
        for rank, (chunk, _score) in enumerate(dense, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
            chunks[chunk.chunk_id] = chunk
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [(chunks[chunk_id], score) for chunk_id, score in ranked]


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def evaluate_retriever(
    label: str,
    search_fn: Callable[[str, int], List[Tuple[Any, float]]],
    queries: List[Dict[str, Any]],
    *,
    embedding_backend: str,
    effective_model_label: str,
    index_backend: str,
    is_fallback: bool,
    total_chunks: int,
    ef_search: Optional[int] = None,
    hnsw_m: Optional[int] = None,
    top_k: int = 3,
    fallback_reason: Optional[str] = None,
) -> Dict[str, Any]:
    # Hard safety invariant: never allow fallback runs to claim bge-large-en
    if is_fallback and "bge" in effective_model_label.lower():
        raise AssertionError(
            f"Refusing to label fallback run as {effective_model_label!r}; "
            "must use 'hash_fallback'."
        )

    in_scope = [q for q in queries if q["query_type"] == "in_scope_paraphrase"]
    ambiguous = [q for q in queries if q["query_type"] == "ambiguous"]
    oos = [q for q in queries if q["query_type"] == "out_of_scope"]

    latencies_ms: List[float] = []
    hits_at_1 = 0
    hits_at_3 = 0
    rrs: List[float] = []
    domain_hits_at_3 = 0
    domain_total = 0
    chunk1_hits_at_3 = 0
    chunk1_total = 0
    in_scope_misses: List[Dict[str, Any]] = []

    for q in in_scope:
        t0 = time.perf_counter()
        results = search_fn(q["query"], top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        target_chunk = q["chunk_id"]
        target_doc = q["doc_id"]
        acceptable = set(q.get("acceptable_chunk_ids") or [target_chunk])
        is_chunk1 = target_chunk.endswith("_chunk_1")
        if is_chunk1:
            chunk1_total += 1

        rank = 0
        for r_idx, (chunk, _score) in enumerate(results):
            if chunk.chunk_id in acceptable:
                rank = r_idx + 1
                break

        if rank == 1:
            hits_at_1 += 1
        if 1 <= rank <= top_k:
            hits_at_3 += 1
            rrs.append(1.0 / rank)
            if is_chunk1:
                chunk1_hits_at_3 += 1
        else:
            rrs.append(0.0)
            in_scope_misses.append(
                {
                    "query_id": q["query_id"],
                    "expected_chunk_id": target_chunk,
                    "top_results": [
                        {"chunk_id": c.chunk_id, "score": round(float(s), 4)}
                        for c, s in results
                    ],
                }
            )

        if q.get("domain_index") is not None:
            domain_total += 1
            if any(c.metadata.get("domain_index") == q["domain_index"] for c, _ in results):
                domain_hits_at_3 += 1

    ambiguous_hits = 0
    ambiguous_details: List[Dict[str, Any]] = []
    for q in ambiguous:
        t0 = time.perf_counter()
        results = search_fn(q["query"], top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        acceptable = set(q.get("acceptable_chunk_ids") or [])
        matched = [c.chunk_id for c, _ in results if c.chunk_id in acceptable]
        if matched:
            ambiguous_hits += 1
        ambiguous_details.append(
            {
                "query_id": q["query_id"],
                "query": q["query"],
                "matched_acceptable": matched,
                "top_results": [
                    {"chunk_id": c.chunk_id, "topic": c.metadata.get("topic"), "score": round(float(s), 4)}
                    for c, s in results
                ],
            }
        )

    oos_top1_scores: List[float] = []
    oos_details: List[Dict[str, Any]] = []
    for q in oos:
        t0 = time.perf_counter()
        results = search_fn(q["query"], top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if results:
            oos_top1_scores.append(float(results[0][1]))
        oos_details.append(
            {
                "query_id": q["query_id"],
                "query": q["query"],
                "top_results": [
                    {"chunk_id": c.chunk_id, "topic": c.metadata.get("topic"), "score": round(float(s), 4)}
                    for c, s in results
                ],
            }
        )

    n_in = len(in_scope)
    return {
        "label": label,
        "embedding_backend": embedding_backend,
        "effective_model_label": effective_model_label,
        "index_backend": index_backend,
        "is_fallback": is_fallback,
        "fallback_reason": fallback_reason,
        "total_chunks": total_chunks,
        "hnsw_m": hnsw_m,
        "ef_search": ef_search,
        "in_scope_count": n_in,
        "recall_at_1": round(hits_at_1 / n_in, 4) if n_in else 0.0,
        "recall_at_3": round(hits_at_3 / n_in, 4) if n_in else 0.0,
        "mrr_at_3": round(sum(rrs) / n_in, 4) if n_in else 0.0,
        "domain_hit_rate_at_3": round(domain_hits_at_3 / domain_total, 4) if domain_total else None,
        "chunk_1_recall_at_3": round(chunk1_hits_at_3 / chunk1_total, 4) if chunk1_total else None,
        "chunk_1_hits": f"{chunk1_hits_at_3}/{chunk1_total}",
        "p50_latency_ms": round(percentile(latencies_ms, 50), 3),
        "p95_latency_ms": round(percentile(latencies_ms, 95), 3),
        "mean_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else 0.0,
        "ambiguous_hit_at_3": round(ambiguous_hits / len(ambiguous), 4) if ambiguous else None,
        "ambiguous_details": ambiguous_details,
        "oos_mean_top1_score": round(sum(oos_top1_scores) / len(oos_top1_scores), 4) if oos_top1_scores else None,
        "oos_max_top1_score": round(max(oos_top1_scores), 4) if oos_top1_scores else None,
        "oos_details": oos_details,
        "in_scope_misses": in_scope_misses,
    }


def format_markdown_table(results: List[Dict[str, Any]], skipped: List[Dict[str, str]]) -> str:
    lines = [
        "| Variant | EMBEDDING_BACKEND | INDEX_BACKEND | efSearch | Recall@1 | Recall@3 | MRR@3 | Chunk-1 R@3 | Domain Hit@3 (diag) | OOS max top-1 | p50 (ms) | p95 (ms) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        if r["is_fallback"] and "bge" in r["label"].lower():
            raise AssertionError(f"Fallback run must never be labeled as bge-large-en: {r['label']}")
        ef = str(r["ef_search"]) if r["ef_search"] is not None else "—"
        dom = f"{r['domain_hit_rate_at_3']:.3f}" if r["domain_hit_rate_at_3"] is not None else "—"
        oos = f"{r['oos_max_top1_score']:.3f}" if r["oos_max_top1_score"] is not None else "—"
        lines.append(
            f"| {r['label']} | `{r['embedding_backend']}` | `{r['index_backend']}` | {ef} "
            f"| {r['recall_at_1']:.3f} | {r['recall_at_3']:.3f} | {r['mrr_at_3']:.3f} "
            f"| {r['chunk_1_hits']} | {dom} | {oos} | {r['p50_latency_ms']:.2f} | {r['p95_latency_ms']:.2f} |"
        )
    for s in skipped:
        lines.append(
            f"| {s['label']} | `{s['embedding_backend']}` | `{s['index_backend']}` | — "
            f"| N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate BM25, hash fallback, and FAISS HNSW (bge-large-en).")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH, help="Path to eval corpus JSONL.")
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL_PATH, help="Path to retrieval eval JSONL.")
    parser.add_argument(
        "--corpus-mode",
        choices=("eval_only", "combined_1000"),
        default="combined_1000",
        help="Use eval corpus only, or combine with 1,000 TranscriptCorpusGenerator distractors.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="SentenceTransformer model name.")
    parser.add_argument("--ef-search", type=int, nargs="+", default=[32, 64, 128], help="HNSW efSearch values to sweep.")
    parser.add_argument("--top-k", type=int, default=3, help="Cutoff k for Recall@k and MRR@k.")
    parser.add_argument(
        "--require-bge",
        action="store_true",
        help="Exit non-zero if sentence-transformers / bge-large-en or faiss fails to load (CI guard).",
    )
    parser.add_argument(
        "--fail-on-fallback",
        action="store_true",
        help="Alias for --require-bge: block silent fallback runs in CI.",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON report.")
    parser.add_argument("--markdown-out", type=Path, default=None, help="Optional path to write Markdown table.")
    args = parser.parse_args()

    require_real = args.require_bge or args.fail_on_fallback

    chunks = build_corpus_chunks(args.corpus, args.corpus_mode)
    queries = load_eval_queries(args.eval)
    logger.info(
        "Loaded %d chunks (mode=%s) and %d eval queries (%d in-scope, %d ambiguous, %d out-of-scope).",
        len(chunks),
        args.corpus_mode,
        len(queries),
        sum(1 for q in queries if q["query_type"] == "in_scope_paraphrase"),
        sum(1 for q in queries if q["query_type"] == "ambiguous"),
        sum(1 for q in queries if q["query_type"] == "out_of_scope"),
    )

    results: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []

    # 1. BM25 / lexical baseline
    bm25 = BM25Retriever(chunks)
    bm25_report = evaluate_retriever(
        label="BM25 (Okapi)",
        search_fn=bm25.search,
        queries=queries,
        embedding_backend="none_lexical",
        effective_model_label="bm25_okapi",
        index_backend="bm25_inverted",
        is_fallback=False,
        total_chunks=len(chunks),
        top_k=args.top_k,
    )
    results.append(bm25_report)

    # 2. Hash fallback control baseline
    hash_ret = HashFallbackRetriever(chunks, dimension=1024)
    hash_report = evaluate_retriever(
        label="Hash fallback (control)",
        search_fn=hash_ret.search,
        queries=queries,
        embedding_backend="hash_fallback",
        effective_model_label="hash_fallback",
        index_backend=hash_ret.index_backend,
        is_fallback=True,
        total_chunks=len(chunks),
        top_k=args.top_k,
        fallback_reason="explicit_control_baseline",
    )
    results.append(hash_report)

    hybrid_hash = HybridRRFRetriever(bm25, hash_ret)
    hybrid_hash_report = evaluate_retriever(
        label="Hybrid RRF (BM25 + hash control)",
        search_fn=hybrid_hash.search,
        queries=queries,
        embedding_backend="hybrid_bm25_hash_fallback",
        effective_model_label="hybrid_hash_fallback",
        index_backend="bm25_rrf_fallback_bruteforce",
        is_fallback=True,
        total_chunks=len(chunks),
        top_k=args.top_k,
        fallback_reason="explicit_control_baseline",
    )
    results.append(hybrid_hash_report)

    # 3. FAISS HNSW (M=16, bge-large-en, L2-normalized) with efSearch sweep
    bge_failure_reason: Optional[str] = None
    if np is None:
        bge_failure_reason = "numpy_not_installed"
    elif SentenceTransformer is None:
        bge_failure_reason = "sentence_transformers_not_installed"
    elif faiss is None:
        bge_failure_reason = "faiss_not_installed"

    if bge_failure_reason is not None:
        logger.warning(
            "EMBEDDING_BACKEND=hash_fallback (dense variant NOT run: %s; "
            "refusing to label fallback results as %s)",
            bge_failure_reason,
            args.model,
        )
        skipped.append(
            {
                "label": f"FAISS HNSW M=16 ({args.model}) [NOT RUN: {bge_failure_reason}]",
                "embedding_backend": "hash_fallback",
                "index_backend": "fallback_bruteforce" if faiss is None else "faiss_hnsw",
                "reason": bge_failure_reason,
            }
        )
        if require_real:
            logger.error("Failing because --require-bge / --fail-on-fallback was set (%s).", bge_failure_reason)
            return 2
    else:
        from rag_engine.indexer import FAISSHNSWIndexer

        try:
            indexer = FAISSHNSWIndexer(
                dimension=1024,
                m=16,
                ef_construction=64,
                ef_search=args.ef_search[0],
                model_name=args.model,
                require_real_model=True,
                require_faiss=True,
            )
            indexer.add_chunks(chunks)
            for ef in args.ef_search:
                indexer.set_ef_search(ef)
                report = evaluate_retriever(
                    label=f"FAISS HNSW M=16 ({args.model})",
                    search_fn=indexer.search,
                    queries=queries,
                    embedding_backend=indexer.embedding_backend,
                    effective_model_label=indexer.effective_model_label,
                    index_backend=indexer.index_backend,
                    is_fallback=indexer.is_fallback,
                    total_chunks=len(chunks),
                    hnsw_m=16,
                    ef_search=ef,
                    top_k=args.top_k,
                    fallback_reason=indexer.embedder.fallback_reason,
                )
                results.append(report)
                hybrid = HybridRRFRetriever(bm25, indexer)
                hybrid_report = evaluate_retriever(
                    label=f"Hybrid RRF (BM25 + {args.model})",
                    search_fn=hybrid.search,
                    queries=queries,
                    embedding_backend=f"hybrid_bm25_{indexer.embedding_backend}",
                    effective_model_label=f"hybrid_{indexer.effective_model_label}",
                    index_backend=f"bm25_rrf_{indexer.index_backend}",
                    is_fallback=indexer.is_fallback,
                    total_chunks=len(chunks),
                    hnsw_m=16,
                    ef_search=ef,
                    top_k=args.top_k,
                    fallback_reason=indexer.embedder.fallback_reason,
                )
                results.append(hybrid_report)
        except Exception as exc:
            logger.warning(
                "EMBEDDING_BACKEND=hash_fallback (failed to load %s / faiss: %s; "
                "refusing to label fallback results as %s)",
                args.model,
                exc,
                args.model,
            )
            skipped.append(
                {
                    "label": f"FAISS HNSW M=16 ({args.model}) [NOT RUN: load_error]",
                    "embedding_backend": "hash_fallback",
                    "index_backend": "unavailable",
                    "reason": str(exc),
                }
            )
            if require_real:
                logger.error("Failing because --require-bge / --fail-on-fallback was set.")
                return 2

    md_table = format_markdown_table(results, skipped)
    print("\n" + md_table + "\n")

    print("Out-of-scope drift (top-1 retrieved passage):")
    for r in results:
        print(f"  [{r['label']}] mean_top1={r['oos_mean_top1_score']} max_top1={r['oos_max_top1_score']}")
        for d in r["oos_details"]:
            top = d["top_results"][0] if d["top_results"] else {}
            print(f"    - {d['query_id']}: {top.get('chunk_id')} ({top.get('topic')}) score={top.get('score')}")

    print("\nAmbiguous query behavior (top-3):")
    for r in results:
        print(f"  [{r['label']}] hit@3={r['ambiguous_hit_at_3']}")
        for d in r["ambiguous_details"]:
            ids = [t["chunk_id"] for t in d["top_results"]]
            print(f"    - {d['query_id']}: returned={ids} matched={d['matched_acceptable']}")

    payload = {
        "corpus_mode": args.corpus_mode,
        "corpus_path": str(args.corpus),
        "eval_path": str(args.eval),
        "total_chunks": len(chunks),
        "results": results,
        "skipped": skipped,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Wrote JSON report to %s", args.json_out)
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md_table + "\n", encoding="utf-8")
        logger.info("Wrote Markdown report to %s", args.markdown_out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
