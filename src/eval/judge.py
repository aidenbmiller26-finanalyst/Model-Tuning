"""Claude LLM-as-judge: rubric scoring (1-5) and position-swapped pairwise wins.

Needs ANTHROPIC_API_KEY. The judge model is strong (default claude-opus-4-8) and is
separate from the frontier *baseline* model so the judge isn't grading its own arm.
"""
from __future__ import annotations

import json
import re
from typing import Any

from ..common import format_pack, load_thresholds

_AXES = ["style", "coherence", "insight", "grounding"]

_RUBRIC = (
    "You are grading sell-side equity earnings commentary against an input pack. "
    "Score 1-5 (5=best) on each axis:\n"
    "- style: house voice — neutral, professional, active, no hype/emojis/first-person\n"
    "- coherence: well-structured, reads cleanly, required sections present\n"
    "- insight: meaningful, non-generic read of the numbers\n"
    "- grounding: all claims/numbers traceable to the pack; no invented figures\n"
    'Return ONLY JSON: {"style":n,"coherence":n,"insight":n,"grounding":n}.'
)


def _client():
    import anthropic
    return anthropic.Anthropic()


def _extract_json(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(m.group(0)) if m else {}


def score_single(pack: dict[str, Any], report: str, model: str | None = None) -> dict[str, Any]:
    model = model or load_thresholds()["judge_model"]
    msg = (
        f"{_RUBRIC}\n\n=== INPUT PACK ===\n{format_pack(pack)}\n\n"
        f"=== REPORT ===\n{report}"
    )
    resp = _client().messages.create(
        model=model, max_tokens=200,
        messages=[{"role": "user", "content": msg}],
    )
    scores = _extract_json(resp.content[0].text)
    clean = {a: float(scores.get(a, 0)) for a in _AXES}
    clean["mean"] = round(sum(clean.values()) / len(_AXES), 3)
    return clean


def _pairwise_once(pack, report_a, report_b, model) -> str:
    msg = (
        "Two earnings reports for the same input pack. Which is better overall "
        "(house style, coherence, insight, grounding)? Reply ONLY one of: A, B, TIE.\n\n"
        f"=== INPUT PACK ===\n{format_pack(pack)}\n\n"
        f"=== REPORT A ===\n{report_a}\n\n=== REPORT B ===\n{report_b}"
    )
    resp = _client().messages.create(
        model=model, max_tokens=5,
        messages=[{"role": "user", "content": msg}],
    )
    out = resp.content[0].text.strip().upper()
    if out.startswith("A"):
        return "A"
    if out.startswith("B"):
        return "B"
    return "TIE"


def pairwise(pack, report_a, report_b, model: str | None = None) -> float:
    """Win score for A vs B in [0,1], averaged over swapped positions to cut bias.
    1.0 = A clearly wins, 0.5 = tie, 0.0 = B clearly wins."""
    model = model or load_thresholds()["judge_model"]
    r1 = _pairwise_once(pack, report_a, report_b, model)       # A in slot A
    r2 = _pairwise_once(pack, report_b, report_a, model)       # A in slot B (swapped)
    s1 = {"A": 1.0, "TIE": 0.5, "B": 0.0}[r1]
    s2 = {"A": 0.0, "TIE": 0.5, "B": 1.0}[r2]                  # invert: A is now "B"
    return round((s1 + s2) / 2, 3)
