"""Compare an LLM answer grader with human calibration labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parent.parent
LABELS_PATH = ROOT / "eval" / "qa_human_labels.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def band(score: float) -> str:
    if score >= 85:
        return "strong"
    if score >= 70:
        return "acceptable"
    if score >= 50:
        return "weak"
    return "insufficient"


def calculate_agreement(rows: Iterable[dict]) -> dict:
    labeled = [
        row for row in rows
        if row.get("human_score") is not None and row.get("llm_score") is not None
    ]
    exact = sum(float(row["human_score"]) == float(row["llm_score"]) for row in labeled)
    band_agreement = sum(
        band(float(row["human_score"])) == band(float(row["llm_score"]))
        for row in labeled
    )
    disagreements = [
        {
            "answer_id": row["answer_id"],
            "human_score": row["human_score"],
            "llm_score": row["llm_score"],
            "human_band": band(float(row["human_score"])),
            "llm_band": band(float(row["llm_score"])),
        }
        for row in labeled
        if band(float(row["human_score"])) != band(float(row["llm_score"]))
    ]
    count = len(labeled)
    return {
        "labeled_count": count,
        "total_template_count": len(list(rows)),
        "exact_agreement": round(exact / count, 4) if count else None,
        "band_agreement": round(band_agreement / count, 4) if count else None,
        "disagreements": disagreements,
    }


if __name__ == "__main__":
    if not LABELS_PATH.exists():
        raise SystemExit(f"Missing human-label file: {LABELS_PATH}")
    rows = load_jsonl(LABELS_PATH)
    report = calculate_agreement(rows)
    print(json.dumps(report, indent=2))
