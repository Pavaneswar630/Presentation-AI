"""LangGraph-powered stateful grounded Q&A coach."""

from __future__ import annotations

import operator
import re
from typing import Annotated, Any, TypedDict

from .ingest import GroundedSlideIngestion


class CoachState(TypedDict, total=False):
    topic: str
    question: str
    user_answer: str
    retrieved_chunks: list[dict[str, Any]]
    score: float
    feedback: str
    next_action: str
    follow_up_count: int
    history: Annotated[list[dict[str, Any]], operator.add]

MAX_FOLLOW_UPS = 2


def retrieve_context(state: CoachState, index: GroundedSlideIngestion) -> dict[str, Any]:
    topic = str(state.get("topic") or "presentation")
    query = f"{topic} {state.get('user_answer') or ''}".strip()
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
    if state.get("follow_up_count", 0):
        question = f"Follow-up: {state.get('feedback')}"
    elif not chunks:
        question = "What is the central claim of this slide, and what evidence supports it?"
    else:
        source = chunks[0]
        question = f"From {source.get('section') or 'this section'}, explain the main point and provide the supporting detail."
    return {"question": question}


def wait_for_answer(state: CoachState) -> dict[str, Any]:
    """Pause the graph until the caller resumes it with the user's answer."""
    from langgraph.types import interrupt

    return {"user_answer": str(interrupt({"question": state.get("question")}))}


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
    count = int(state.get("follow_up_count", 0))
    follow_up = score < 70.0 and count < MAX_FOLLOW_UPS
    return {
        "score": score,
        "feedback": feedback,
        "history": [history_entry],
        "follow_up_count": count + 1 if follow_up else count,
        "next_action": "follow_up" if follow_up else "advance",
    }


def route_next(state: CoachState) -> str:
    return "follow_up" if state.get("next_action") == "follow_up" else "advance"


def build_qa_coach_graph(index: GroundedSlideIngestion):
    """Build the coach graph. It pauses for each answer and resumes by thread_id."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph

    def retrieve_from_index(state: CoachState) -> dict[str, Any]:
        return retrieve_context(state, index)

    graph = StateGraph(CoachState)
    graph.add_node("retrieve_context", retrieve_from_index)
    graph.add_node("ask_question", ask_question)
    graph.add_node("wait_for_answer", wait_for_answer)
    graph.add_node("retrieve_answer_context", retrieve_from_index)
    graph.add_node("score_answer", score_answer)
    graph.add_edge(START, "retrieve_context")
    graph.add_edge("retrieve_context", "ask_question")
    graph.add_edge("ask_question", "wait_for_answer")
    graph.add_edge("wait_for_answer", "retrieve_answer_context")
    graph.add_edge("retrieve_answer_context", "score_answer")
    graph.add_conditional_edges(
        "score_answer",
        lambda state: state["next_action"],
        {"follow_up": "retrieve_context", "advance": END},
    )
    return graph.compile(checkpointer=InMemorySaver())
