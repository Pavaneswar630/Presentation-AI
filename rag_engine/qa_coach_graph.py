"""LangGraph-powered stateful grounded Q&A coach."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Annotated, Any, Iterable, Optional, TypedDict

from .ingest import GroundedSlideIngestion


class CoachState(TypedDict, total=False):
    slides_index: GroundedSlideIngestion
    question: str
    user_answer: str
    retrieved_chunks: list[dict[str, Any]]
    score: float
    feedback: str
    follow_up_count: int
    history: Annotated[list[dict[str, Any]], lambda left, right: left + right]


def _topic_from_answer(state: CoachState) -> str:
    return str(state.get("question") or state.get("history", [{}])[0].get("topic") or "presentation")


def retrieve_context(state: CoachState) -> dict[str, Any]:
    index = state["slides_index"]
    topic = _topic_from_answer(state)
    answer = str(state.get("user_answer") or "")
    query = f"{topic} {answer}".strip()
    results = index.hybrid_search(query=query, top_k=3)
    chunks = [
        {
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.metadata.get("doc_id", chunk.transcript_id),
            "section": chunk.metadata.get("section", ""),
            "text": chunk.text,
            "score": round(score, 6),
        }
        for chunk, score in results
    ]
    return {"retrieved_chunks": chunks}


def ask_question(state: CoachState) -> dict[str, Any]:
    chunks = state.get("retrieved_chunks") or []
    if not chunks:
        question = "What is the central claim of this slide, and what evidence supports it?"
    else:
        source = chunks[0]
        question = f"From {source.get('section') or 'this section'}, explain the main point and provide the supporting detail."
    return {"question": question, "follow_up_count": int(state.get("follow_up_count", 0))}


def score_answer(state: CoachState) -> dict[str, Any]:
    answer = str(state.get("user_answer", "")).strip()
    chunks = state.get("retrieved_chunks") or []
    evidence = " ".join(chunk["text"].lower() for chunk in chunks)
    answer_terms = set(re.findall(r"\b[\w%-]+\b", answer.lower()))
    evidence_terms = set(re.findall(r"\b[\w%-]+\b", evidence))
    overlap = len(answer_terms & evidence_terms)
    grounding = min(1.0, overlap / max(8, len(answer_terms))) if answer_terms else 0.0
    completeness = min(1.0, len(answer.split()) / 35.0)
    clarity = 1.0 if answer and answer[-1:] in ".!? " else 0.6
    score = round(100.0 * (0.55 * grounding + 0.25 * completeness + 0.20 * clarity), 1)
    if grounding < 0.25:
        feedback = "Ground your answer in details from the slide and cite the source point explicitly."
    elif completeness < 0.6:
        feedback = "Add the missing evidence or explain why the detail matters."
    else:
        feedback = "Your answer is grounded and clear; add a short concrete example if needed."
    history_entry = {
        "question": state.get("question"),
        "user_answer": answer,
        "retrieved_chunk_ids": [chunk["chunk_id"] for chunk in chunks],
        "score": score,
        "feedback": feedback,
    }
    weak = score < 70.0
    next_follow_up_count = int(state.get("follow_up_count", 0)) + (1 if weak else 0)
    return {
        "score": score,
        "feedback": feedback,
        "history": [history_entry],
        "follow_up_count": next_follow_up_count,
        "next_action": "follow_up" if weak and next_follow_up_count <= 2 else "advance",
    }


def route_next(state: CoachState) -> str:
    score = float(state.get("score", 0.0))
    follow_up_count = int(state.get("follow_up_count", 0))
    if score < 70.0 and follow_up_count < 2:
        return "follow_up"
    return "advance"


def build_qa_coach_graph(index: GroundedSlideIngestion):
    """Build a LangGraph StateGraph, or return a dependency-free compiled fallback."""
    try:
        from langgraph.graph import END, StateGraph
    except ImportError:
        return GroundedCoachFallback(index)

    graph = StateGraph(CoachState)
    graph.add_node("retrieve_context", retrieve_context)
    graph.add_node("ask_question", ask_question)
    graph.add_node("score_answer", score_answer)
    graph.set_entry_point("retrieve_context")
    graph.add_edge("retrieve_context", "ask_question")

    def start_answer(state: CoachState) -> dict[str, Any]:
        return state

    graph.add_node("start_answer", start_answer)
    graph.add_edge("ask_question", "start_answer")
    graph.add_edge("start_answer", "score_answer")
    graph.add_conditional_edges(
        "score_answer",
        route_next,
        {"follow_up": "retrieve_context", "advance": END},
    )
    return graph.compile()


class GroundedCoachFallback:
    """Functional fallback used only when langgraph is not installed."""

    def __init__(self, index: GroundedSlideIngestion):
        self.index = index

    def invoke(self, state: dict[str, Any]) -> dict[str, Any]:
        state = dict(state)
        state["slides_index"] = self.index
        state.update(retrieve_context(state))
        state.update(ask_question(state))
        state.update(score_answer(state))
        state["next_action"] = route_next(state)
        return state
