"""Unit and integration tests for the Offline RAG Pipeline."""

import logging
import pytest
from rag_engine.chunker import TranscriptDocument, TranscriptChunker
from rag_engine.indexer import BGEEmbedder, FAISSHNSWIndexer
from rag_engine.retriever import CoachingRetriever
from rag_engine.corpus_generator import TranscriptCorpusGenerator
from rag_engine.evaluation import RAGEvaluationHarness


def test_transcript_chunker_sizes_and_overlap():
    """Verify that chunker strictly respects 256-token size and 32-token overlap."""
    chunker = TranscriptChunker(chunk_size=256, chunk_overlap=32)
    
    # Generate content with exactly 500 words
    words = [f"word_{i}" for i in range(500)]
    doc = TranscriptDocument(
        transcript_id="doc_test_1",
        title="Pacing Workshop",
        speaker="Speaker A",
        topic="Cadence",
        content=" ".join(words)
    )
    
    chunks = chunker.chunk_document(doc)
    assert len(chunks) >= 2
    
    # First chunk should have at most 256 tokens
    assert chunks[0].token_count <= 256
    assert chunks[0].start_token_idx == 0
    assert chunks[0].end_token_idx <= 256
    
    # Second chunk should start at 256 - 32 = 224
    assert chunks[1].start_token_idx == 224
    assert chunks[1].metadata["title"] == "Pacing Workshop"


def test_faiss_hnsw_indexer_indexing_and_search():
    """Verify that FAISS HNSW M=16 indexer embeds, indexes, and queries vectors."""
    indexer = FAISSHNSWIndexer(dimension=1024, m=16, ef_construction=64, ef_search=32)
    chunker = TranscriptChunker(chunk_size=256, chunk_overlap=32)
    
    docs = [
        TranscriptDocument(
            transcript_id="posture_doc",
            title="Spinal Alignment",
            speaker="Coach",
            topic="Posture",
            content="Maintain an upright spine and level shoulders to project authority."
        ),
        TranscriptDocument(
            transcript_id="speed_doc",
            title="Speech Speed",
            speaker="Coach",
            topic="Cadence",
            content="Regulate speech to 140 words per minute and use deliberate pausing."
        )
    ]
    
    chunks = chunker.chunk_corpus(docs)
    indexer.add_chunks(chunks)
    assert indexer.total_indexed == 2
    
    # Search for posture
    results = indexer.search(query="How to keep my spine straight?", top_k=2)
    assert len(results) == 2
    top_chunk, score = results[0]
    assert "spine" in top_chunk.text.lower() or "shoulders" in top_chunk.text.lower()


def test_coaching_retriever_defect_mapping():
    """Verify CoachingRetriever maps presentation defects to coaching guidance."""
    indexer = FAISSHNSWIndexer(dimension=1024, m=16, ef_construction=64, ef_search=32)
    chunker = TranscriptChunker(chunk_size=256, chunk_overlap=32)
    
    doc = TranscriptDocument(
        transcript_id="doc_fillers",
        title="Eliminating Fillers",
        speaker="Coach",
        topic="Speech Disfluencies",
        content="Replace vocalized fillers like um and uh with silent two-second pauses."
    )
    indexer.add_chunks(chunker.chunk_corpus([doc]))
    
    retriever = CoachingRetriever(indexer)
    advice_list = retriever.retrieve_for_defect("FILLER_WORD_CLUSTER", top_k=1)
    
    assert len(advice_list) == 1
    assert "um" in advice_list[0].recommendation.lower() or "filler" in advice_list[0].recommendation.lower()


def test_embedder_logs_hash_fallback_explicitly(caplog):
    """Verify fallback embeddings log EMBEDDING_BACKEND=hash_fallback and never masquerade as bge-large-en."""
    with caplog.at_level(logging.WARNING, logger="presentation_ai.rag_engine.indexer"):
        embedder = BGEEmbedder(force_backend="hash_fallback")

    assert embedder.backend == "hash_fallback"
    assert embedder.effective_model_label == "hash_fallback"
    assert embedder.is_fallback is True
    assert "bge" not in embedder.effective_model_label.lower()
    assert any("EMBEDDING_BACKEND=hash_fallback" in rec.message for rec in caplog.records)


def test_rag_evaluation_harness_passage_scoring_and_fallback_guard():
    """Verify passage-level scoring stops domain-level false positives and flags fallback runs."""
    corpus, test_pairs = TranscriptCorpusGenerator.generate_corpus(count=40)
    chunker = TranscriptChunker(chunk_size=256, chunk_overlap=32)
    indexer = FAISSHNSWIndexer(
        dimension=1024,
        m=16,
        ef_construction=64,
        ef_search=32,
        force_embedding_backend="hash_fallback",
    )

    harness = RAGEvaluationHarness(indexer=indexer, chunker=chunker, target_hit_rate_at_3=0.82)
    total_chunks = harness.build_and_index_corpus(corpus)
    assert total_chunks >= 40

    report = harness.evaluate(test_pairs, top_k=3)

    assert report["scoring_mode"] == "passage"
    assert report["embedding_backend"] == "hash_fallback"
    assert report["effective_model_label"] == "hash_fallback"
    assert report["embedding_is_fallback"] is True
    assert report["sla_achieved"] is False
    assert report["sla_status"] == "UNVERIFIED_FALLBACK"
    assert "p50_latency_ms" in report
    assert "p95_latency_ms" in report
    # Diagnostic domain overlap is tracked separately and must not inflate passage recall
    assert report["domain_hit_rate_at_3"] is not None
    assert report["recall_at_3"] <= report["domain_hit_rate_at_3"]


def test_rag_evaluation_harness_hit_rate_sla():
    """Enforce Hit Rate@3 >= 0.82 only when real bge-large-en embeddings are loaded."""
    indexer = FAISSHNSWIndexer(dimension=1024, m=16, ef_construction=64, ef_search=32)
    if indexer.embedder.is_fallback:
        pytest.skip(
            f"EMBEDDING_BACKEND={indexer.embedding_backend}: "
            "skipping bge-large-en SLA assertion on fallback backend"
        )

    corpus, test_pairs = TranscriptCorpusGenerator.generate_corpus(count=1000)
    chunker = TranscriptChunker(chunk_size=256, chunk_overlap=32)
    harness = RAGEvaluationHarness(indexer=indexer, chunker=chunker, target_hit_rate_at_3=0.82)
    total_chunks = harness.build_and_index_corpus(corpus)
    assert total_chunks >= 1000

    report = harness.evaluate(test_pairs, top_k=3)
    assert report["embedding_is_fallback"] is False
    assert report["recall_at_3"] >= 0.82
    assert report["sla_achieved"] is True
    assert report["mrr_at_3"] > 0.70
    assert report["average_latency_ms"] < 25.0


def test_grounded_ingestion_indexes_jsonl_with_metadata():
    from rag_engine.ingest import GroundedSlideIngestion

    ingestion = GroundedSlideIngestion()
    count = ingestion.index_paths(["eval/corpus.jsonl"])
    assert count >= 40
    assert ingestion.chunks
    assert all(chunk.metadata.get("doc_id") for chunk in ingestion.chunks)
    lexical = ingestion.lexical_search("grounded stance and knees", top_k=3)
    hybrid = ingestion.hybrid_search("grounded stance and knees", top_k=3)
    assert lexical
    assert hybrid


def test_grounded_coach_graph_pauses_and_caps_follow_ups():
    from langgraph.types import Command
    from rag_engine.ingest import GroundedSlideIngestion
    from rag_engine.qa_coach_graph import build_qa_coach_graph

    ingestion = GroundedSlideIngestion()
    ingestion.index_paths(["eval/corpus.jsonl"])
    graph = build_qa_coach_graph(ingestion)
    config = {"configurable": {"thread_id": "grounded-coach-test"}}
    started = graph.invoke(
        {"topic": "grounded stance", "follow_up_count": 0, "history": []}, config
    )
    assert started["question"]
    assert started["retrieved_chunks"]
    assert "score" not in started
    assert "__interrupt__" in started
    assert started["history"] == []

    for turn in range(1, 4):
        result = graph.invoke(Command(resume="no idea"), config)
        assert len(result["history"]) == turn
    assert result["next_action"] == "advance"
    assert not graph.get_state(config).next
