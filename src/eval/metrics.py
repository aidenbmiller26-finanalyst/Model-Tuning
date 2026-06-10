"""Deterministic metrics: format adherence + number grounding.

These encode the HARD RULES from config/style_spec.md. They need no API and run on
every output. Number grounding is the financial-integrity check: every number in the
report must trace back to the input pack (directly or by simple arithmetic).
"""
from __future__ import annotations

import re
from typing import Any

from ..common import MAX_WORDS, MIN_WORDS, REQUIRED_SECTIONS

_NUM_RE = re.compile(r"-?\$?\s?\d[\d,]*(?:\.\d+)?")


def _word_count(text: str) -> int:
    return len(text.split())


def format_adherence(text: str) -> dict[str, Any]:
    """All required sections present (in order), length in bounds, metrics table present."""
    missing = [s for s in REQUIRED_SECTIONS if not re.search(rf"^##\s*{re.escape(s)}",
                                                             text, re.MULTILINE | re.IGNORECASE)]
    # order check
    positions = [text.lower().find(f"## {s.lower()}") for s in REQUIRED_SECTIONS]
    ordered = all(a < b for a, b in zip(positions, positions[1:]) if a >= 0 and b >= 0)
    wc = _word_count(text)
    length_ok = MIN_WORDS <= wc <= MAX_WORDS
    has_table = bool(re.search(r"\|.*\|", text)) and "Key Metrics" in text
    passed = not missing and ordered and length_ok and has_table
    return {
        "passed": passed,
        "missing_sections": missing,
        "ordered": ordered,
        "word_count": wc,
        "length_ok": length_ok,
        "has_metrics_table": has_table,
    }


def _parse_num(tok: str) -> float | None:
    tok = tok.replace("$", "").replace(",", "").replace(" ", "")
    try:
        return float(tok)
    except ValueError:
        return None


def _pack_values(pack: dict[str, Any]) -> list[float]:
    vals: list[float] = []
    for group in ("metrics", "segments"):
        for m in (pack.get(group) or {}).values():
            if isinstance(m, dict):
                for k in ("value", "prior_year_value"):
                    v = m.get(k)
                    if isinstance(v, (int, float)):
                        vals.append(float(v))
            elif isinstance(m, (int, float)):
                vals.append(float(m))
    return vals


def _derivable(pack: dict[str, Any]) -> set[float]:
    """Numbers reachable by simple, analyst-standard arithmetic on pack fields."""
    out: set[float] = set()
    metrics = pack.get("metrics") or {}

    def cur(name):
        m = metrics.get(name)
        return m.get("value") if isinstance(m, dict) else None

    def prior(name):
        m = metrics.get(name)
        return m.get("prior_year_value") if isinstance(m, dict) else None

    # YoY % and absolute deltas for every metric AND segment.
    for group in (metrics, pack.get("segments") or {}):
        for name, m in group.items():
            if not isinstance(m, dict):
                continue
            v, p = m.get("value"), m.get("prior_year_value")
            if isinstance(v, (int, float)) and isinstance(p, (int, float)) and p:
                out.add(round((v - p) / abs(p) * 100, 1))
                out.add(round(v - p, 2))
    # Margins (component / revenue * 100), current and prior.
    rev, rev_p = cur("Revenue"), prior("Revenue")
    for comp in ("Gross Profit", "Operating Income", "Net Income"):
        if isinstance(cur(comp), (int, float)) and isinstance(rev, (int, float)) and rev:
            out.add(round(cur(comp) / rev * 100, 1))
        if isinstance(prior(comp), (int, float)) and isinstance(rev_p, (int, float)) and rev_p:
            out.add(round(prior(comp) / rev_p * 100, 1))
    return out


def _is_grounded(n: float, pack_vals: list[float], derivable: set[float],
                 period: str) -> bool:
    # small integers (bullet counts, "3-5") and the reporting year are benign.
    if n == int(n) and 0 <= n <= 12:
        return True
    if re.search(rf"\b{int(n)}\b", period or ""):  # e.g. 2024
        return True
    tol_abs, tol_rel = 0.05, 0.012
    for ref in pack_vals + list(derivable):
        if abs(n - ref) <= max(tol_abs, abs(ref) * tol_rel):
            return True
    return False


def number_grounding(text: str, pack: dict[str, Any]) -> dict[str, Any]:
    pack_vals = _pack_values(pack)
    derivable = _derivable(pack)
    period = pack.get("period", "")
    nums = [v for v in (_parse_num(t) for t in _NUM_RE.findall(text)) if v is not None]
    ungrounded = [n for n in nums if not _is_grounded(n, pack_vals, derivable, period)]
    rate = (len(ungrounded) / len(nums)) if nums else 0.0
    return {
        "n_numbers": len(nums),
        "n_ungrounded": len(ungrounded),
        "ungrounded_examples": ungrounded[:8],
        "hallucinated_rate": round(rate, 4),
    }


def score_deterministic(text: str, pack: dict[str, Any]) -> dict[str, Any]:
    return {"format": format_adherence(text), "grounding": number_grounding(text, pack)}
