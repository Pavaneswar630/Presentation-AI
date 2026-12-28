"""Grounded ingestion for slide, notes, text, and JSONL documents."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

from .chunker import TranscriptChunk, TranscriptChunker, TranscriptDocument
from .indexer import FAISSHNSWIndexer


class BM25Index:
    """Small dependency-free Okapi BM25 index."""

    def __init__(self, chunks: list[TranscriptChunk]):
        self.chunks = chunks
        self.stopwords = {
            "the", "a", "an", "and", "or", "to", "of", "for", "in", "on",
            "with", "is", "are", "as", "by", "that", "this", "it", "be",
        }
        self.doc_tokens = [self.tokenize(self._text(c)) for c in chunks]
        self.doc_lens = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 0.0
        df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        self.idf = {
            term: math.log(1 + (len(chunks) - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def tokenize(self, text: str) -> list[str]:
        return [
            word for word in re.findall(r"\b[\w%-]+\b", text.lower())
            if word not in self.stopwords and len(word) > 1
        ]

    @staticmethod
    def _text(chunk: TranscriptChunk) -> str:
        return f"{chunk.metadata.get('topic', '')} {chunk.metadata.get('section', '')} {chunk.text}"

    def search(self, query: str, top_k: int = 3) -> list[tuple[TranscriptChunk, float]]:
        query_terms = self.tokenize(query)
        scored: list[tuple[float, int]] = []
        for index, tokens in enumerate(self.doc_tokens):
            tf = Counter(tokens)
            length_norm = 1 - 0.75 + 0.75 * (self.doc_lens[index] / self.avgdl if self.avgdl else 0)
            score = 0.0
            for term in set(query_terms):
                frequency = tf.get(term, 0)
                if frequency:
                    score += self.idf.get(term, 0.0) * (
                        frequency * 2.5 / (frequency + 1.5 * length_norm)
                    )
            scored.append((score, index))
        scored.sort(reverse=True)
        return [(self.chunks[index], score) for score, index in scored[:top_k]]


class GroundedSlideIngestion:
    """Parse real documents, chunk them, and build lexical/dense indexes."""

    def __init__(
        self,
        chunk_size: int = 256,
        chunk_overlap: int = 32,
        dimension: int = 1024,
    ):
        self.chunker = TranscriptChunker(chunk_size, chunk_overlap)
        self.indexer = FAISSHNSWIndexer(dimension=dimension)
        self.chunks: list[TranscriptChunk] = []
        self.bm25: Optional[BM25Index] = None

    def load_path(self, path: str | Path) -> list[TranscriptDocument]:
        source = Path(path)
        if source.is_dir():
            documents: list[TranscriptDocument] = []
            for file_path in sorted(source.iterdir()):
                if file_path.is_file():
                    documents.extend(self.load_path(file_path))
            return documents
        if not source.exists():
            raise FileNotFoundError(source)

        suffix = source.suffix.lower()
        if suffix == ".jsonl":
            return self._load_jsonl(source)
        if suffix in {".txt", ".md"}:
            return self._load_text(source)
        if suffix == ".pdf":
            try:
                import pypdf
            except ImportError as exc:
                raise RuntimeError("Install pypdf to ingest PDF slides or notes") from exc
            reader = pypdf.PdfReader(str(source))
            documents = []
            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    documents.append(TranscriptDocument(
                        transcript_id=f"{source.stem}_p{page_number}",
                        title=source.stem,
                        speaker="",
                        topic="",
                        content=text,
                        metadata={"doc_id": f"{source.stem}_p{page_number}", "section": f"Page {page_number}", "source": str(source)},
                    ))
            return documents
        if suffix == ".pptx":
            try:
                from pptx import Presentation
            except ImportError as exc:
                raise RuntimeError("Install python-pptx to ingest PPTX slides") from exc
            presentation = Presentation(str(source))
            documents = []
            for slide_number, slide in enumerate(presentation.slides, start=1):
                text = "\n".join(
                    shape.text.strip()
                    for shape in slide.shapes
                    if hasattr(shape, "text") and shape.text.strip()
                )
                if text:
                    documents.append(TranscriptDocument(
                        transcript_id=f"{source.stem}_slide_{slide_number}",
                        title=source.stem,
                        speaker="",
                        topic="",
                        content=text,
                        metadata={"doc_id": f"{source.stem}_slide_{slide_number}", "section": f"Slide {slide_number}", "source": str(source)},
                    ))
            return documents
        if suffix == ".docx":
            try:
                import docx
            except ImportError as exc:
                raise RuntimeError("Install python-docx to ingest DOCX notes") from exc
            parsed = docx.Document(str(source))
            text = "\n".join(paragraph.text for paragraph in parsed.paragraphs if paragraph.text.strip())
            return [TranscriptDocument(
                transcript_id=source.stem,
                title=source.stem,
                speaker="",
                topic="",
                content=text,
                metadata={"doc_id": source.stem, "section": "Document", "source": str(source)},
            )] if text else []
        raise ValueError(f"Unsupported input format: {suffix}")

    def _load_text(self, source: Path) -> list[TranscriptDocument]:
        text = source.read_text(encoding="utf-8")
        section = source.stem
        section_match = re.search(r"^#+\s+(.+)$", text, re.MULTILINE)
        if section_match:
            section = section_match.group(1).strip()
        return [TranscriptDocument(
            transcript_id=source.stem,
            title=source.stem,
            speaker="",
            topic=section,
            content=text,
            metadata={"doc_id": source.stem, "section": section, "source": str(source)},
        )]

    def _load_jsonl(self, source: Path) -> list[TranscriptDocument]:
        documents = []
        with source.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                doc_id = str(row.get("doc_id") or row.get("transcript_id") or f"{source.stem}_{line_number}")
                section = str(row.get("section") or row.get("title") or "Document")
                documents.append(TranscriptDocument(
                    transcript_id=doc_id,
                    title=str(row.get("title") or doc_id),
                    speaker=str(row.get("speaker") or ""),
                    topic=str(row.get("topic") or section),
                    content=str(row.get("content") or row.get("text") or ""),
                    metadata={
                        "doc_id": doc_id,
                        "section": section,
                        "source": str(source),
                        **{key: value for key, value in row.items() if key not in {"content", "text"}},
                    },
                ))
        return documents

    def index_paths(self, paths: Iterable[str | Path]) -> int:
        documents = []
        for path in paths:
            documents.extend(self.load_path(path))
        self.chunks = self.chunker.chunk_corpus(documents)
        for chunk in self.chunks:
            chunk.metadata.setdefault("doc_id", chunk.transcript_id)
            chunk.metadata.setdefault("section", chunk.metadata.get("topic", "Document"))
        self.indexer.add_chunks(self.chunks)
        self.bm25 = BM25Index(self.chunks)
        return len(self.chunks)

    def dense_search(self, query: str, top_k: int = 3):
        return self.indexer.search(query, top_k)

    def lexical_search(self, query: str, top_k: int = 3):
        return self.bm25.search(query, top_k) if self.bm25 else []

    def hybrid_search(self, query: str, top_k: int = 3, rrf_k: int = 60):
        """Reciprocal-rank-fusion of BM25 and dense results."""
        lexical = self.lexical_search(query, top_k * 2)
        dense = self.dense_search(query, top_k * 2)
        scores: dict[str, float] = {}
        chunks: dict[str, TranscriptChunk] = {}
        for rank, (chunk, _score) in enumerate(lexical, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            chunks[chunk.chunk_id] = chunk
        for rank, (chunk, _score) in enumerate(dense, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            chunks[chunk.chunk_id] = chunk
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [(chunks[chunk_id], score) for chunk_id, score in ranked]
