"""Evaluation harness for RAG retrieval using passage-level Recall@k and MRR@k."""

import logging
import time
from typing import List, Dict, Any
import numpy as np

from .chunker import TranscriptChunker, TranscriptDocument
from .indexer import FAISSHNSWIndexer
from .corpus_generator import TranscriptCorpusGenerator

logger = logging.getLogger("presentation_ai.rag_engine.evaluation")


class RAGEvaluationHarness:
    """Benchmark harness validating passage-level Recall@3, MRR@3, and latency.

    Domain-level overlap is reported separately as ``domain_hit_rate_at_*`` and is
    never counted toward passage-level ``recall_at_*`` or ``hit_rate_at_*`` so a
    hash fallback cannot mask poor retrieval quality.
    """

    def __init__(
        self,
        indexer: FAISSHNSWIndexer,
        chunker: TranscriptChunker,
        target_hit_rate_at_3: float = 0.82
    ):
        self.indexer = indexer
        self.chunker = chunker
        self.target_hit_rate_at_3 = target_hit_rate_at_3

    def build_and_index_corpus(self, documents: List[TranscriptDocument]) -> int:
        """Chunks and indexes the corpus with 256-token chunks and 32-token overlap."""
        logger.info("Chunking %d transcript documents (256/32 tokens)...", len(documents))
        t0 = time.perf_counter()
        chunks = self.chunker.chunk_corpus(documents)
        chunk_time_s = time.perf_counter() - t0
        logger.info("Generated %d chunks in %.2fs.", len(chunks), chunk_time_s)

        logger.info(
            "Indexing chunks (EMBEDDING_BACKEND=%s, INDEX_BACKEND=%s, M=%d, efConstruction=%d)...",
            self.indexer.embedding_backend,
            self.indexer.index_backend,
            self.indexer.m,
            self.indexer.ef_construction,
        )
        t1 = time.perf_counter()
        self.indexer.add_chunks(chunks)
        index_time_s = time.perf_counter() - t1
        logger.info("Indexed %d chunks in %.2fs.", len(chunks), index_time_s)

        return len(chunks)

    def evaluate(
        self,
        test_pairs: List[Dict[str, Any]],
        top_k: int = 3
    ) -> Dict[str, Any]:
        """Runs passage-level evaluation over ground-truth query-passage pairs.

        Passage-level metrics require exact ``chunk_id`` (if specified) or exact
        ``doc_id`` / ``target_transcript_id`` match. Domain-level overlap is
        tracked separately for diagnostic comparison only.
        """
        if not test_pairs:
            raise ValueError("Test pairs list cannot be empty.")

        total_queries = len(test_pairs)
        passage_hits_at_1 = 0
        passage_hits_at_k = 0
        passage_reciprocal_ranks: List[float] = []

        domain_evaluated = 0
        domain_hits_at_1 = 0
        domain_hits_at_k = 0
        latencies_ms: List[float] = []

        logger.info(
            "Starting passage-level evaluation of %d queries (top_k=%d, EMBEDDING_BACKEND=%s, INDEX_BACKEND=%s)...",
            total_queries,
            top_k,
            self.indexer.embedding_backend,
            self.indexer.index_backend,
        )

        for pair in test_pairs:
            query = pair["query"]
            target_chunk_id = pair.get("chunk_id") or pair.get("target_chunk_id")
            acceptable_chunk_ids = set(pair.get("acceptable_chunk_ids") or [])
            if target_chunk_id:
                acceptable_chunk_ids.add(target_chunk_id)
            target_id = pair.get("target_transcript_id") or pair.get("doc_id")
            target_topic = pair.get("target_topic") or pair.get("domain")
            expected_domain = pair.get("expected_domain_idx", pair.get("domain_index"))

            t_start = time.perf_counter()
            results = self.indexer.search(query=query, top_k=top_k)
            t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            latencies_ms.append(t_elapsed_ms)

            # Passage-level match (strict chunk_id or doc_id; NEVER domain overlap)
            passage_rank = 0
            for r_idx, (chunk, _score) in enumerate(results):
                if acceptable_chunk_ids:
                    if chunk.chunk_id in acceptable_chunk_ids:
                        passage_rank = r_idx + 1
                        break
                elif target_id is not None and chunk.transcript_id == target_id:
                    passage_rank = r_idx + 1
                    break

            if passage_rank == 1:
                passage_hits_at_1 += 1
            if 1 <= passage_rank <= top_k:
                passage_hits_at_k += 1
                passage_reciprocal_ranks.append(1.0 / passage_rank)
            else:
                passage_reciprocal_ranks.append(0.0)

            # Separate diagnostic domain-level match
            if expected_domain is not None or target_topic is not None:
                domain_evaluated += 1
                domain_rank = 0
                for r_idx, (chunk, _score) in enumerate(results):
                    chunk_domain = chunk.metadata.get("domain_index")
                    chunk_topic = chunk.metadata.get("topic")
                    if (expected_domain is not None and chunk_domain == expected_domain) or (
                        target_topic is not None and chunk_topic == target_topic
                    ):
                        domain_rank = r_idx + 1
                        break
                if domain_rank == 1:
                    domain_hits_at_1 += 1
                if 1 <= domain_rank <= top_k:
                    domain_hits_at_k += 1

        recall_at_1 = passage_hits_at_1 / total_queries
        recall_at_3 = passage_hits_at_k / total_queries
        mrr_at_3 = float(np.mean(passage_reciprocal_ranks))
        average_latency_ms = float(np.mean(latencies_ms))
        p50_latency_ms = float(np.percentile(latencies_ms, 50))
        p95_latency_ms = float(np.percentile(latencies_ms, 95))

        backend_info = self.indexer.backend_info()
        if backend_info["embedding_is_fallback"]:
            sla_achieved = False
            sla_status = "UNVERIFIED_FALLBACK"
            logger.warning(
                "EMBEDDING_BACKEND=%s — SLA cannot be marked achieved on fallback embeddings.",
                backend_info["embedding_backend"],
            )
        else:
            sla_achieved = recall_at_3 >= self.target_hit_rate_at_3
            sla_status = "MET" if sla_achieved else "MISSED"

        report = {
            **backend_info,
            "scoring_mode": "passage",
            "total_queries_evaluated": total_queries,
            "total_chunks_in_index": self.indexer.total_indexed,
            "hnsw_m": self.indexer.m,
            "ef_search": self.indexer.ef_search,
            "recall_at_1": round(recall_at_1, 4),
            "recall_at_3": round(recall_at_3, 4),
            "hit_rate_at_1": round(recall_at_1, 4),
            "hit_rate_at_3": round(recall_at_3, 4),
            "domain_hit_rate_at_1": round(domain_hits_at_1 / domain_evaluated, 4) if domain_evaluated else None,
            "domain_hit_rate_at_3": round(domain_hits_at_k / domain_evaluated, 4) if domain_evaluated else None,
            "target_hit_rate_at_3": self.target_hit_rate_at_3,
            "sla_achieved": sla_achieved,
            "sla_status": sla_status,
            "mrr_at_3": round(mrr_at_3, 4),
            "average_latency_ms": round(average_latency_ms, 2),
            "p50_latency_ms": round(p50_latency_ms, 2),
            "p95_latency_ms": round(p95_latency_ms, 2),
        }

        logger.info(
            "Evaluation Complete! EMBEDDING_BACKEND=%s INDEX_BACKEND=%s "
            "Passage Recall@3: %.4f (Domain Hit@3: %s) MRR@3: %.4f SLA: %s",
            report["embedding_backend"],
            report["index_backend"],
            recall_at_3,
            report["domain_hit_rate_at_3"],
            mrr_at_3,
            sla_status,
        )
        return report


def run_full_1000_transcript_benchmark(target_hit_rate: float = 0.82) -> Dict[str, Any]:
    """Convenience runner executing the end-to-end 1,000 transcript benchmark."""
    documents, test_pairs = TranscriptCorpusGenerator.generate_corpus(count=1000)
    chunker = TranscriptChunker(chunk_size=256, chunk_overlap=32)
    indexer = FAISSHNSWIndexer(dimension=1024, m=16, ef_construction=64, ef_search=32)
    harness = RAGEvaluationHarness(indexer=indexer, chunker=chunker, target_hit_rate_at_3=target_hit_rate)

    harness.build_and_index_corpus(documents)
    return harness.evaluate(test_pairs, top_k=3)
