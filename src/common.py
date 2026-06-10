"""Shared helpers: prompt construction, I/O, config.

The single most important thing here is `build_messages`: the EXACT same
system+user message must be used at training time (build_dataset), baseline time
(baselines), eval time (run_eval) and inference time (generate_report). If these
drift, evals silently lie. So everyone imports it from here.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config"

# Must match config/style_spec.md section headers exactly.
REQUIRED_SECTIONS = ["Headline", "Quarter Highlights", "Key Metrics", "Outlook", "Risks"]
MIN_WORDS, MAX_WORDS = 180, 450

SYSTEM_PROMPT = (
    "You are a sell-side equity analyst. Given a structured input pack of one "
    "company's quarterly financials, write neutral, professional earnings commentary "
    "in Markdown with EXACTLY these sections, in order:\n"
    "## Headline (one sentence, <=30 words)\n"
    "## Quarter Highlights (3-5 bullets, each citing a metric and its YoY/QoQ move)\n"
    "## Key Metrics (a table: Metric | Value | YoY; include Revenue, EPS, Margin)\n"
    "## Outlook (2-4 hedged, forward-looking sentences)\n"
    "## Risks (2-3 concrete bullets)\n"
    "Total length 180-450 words. HARD RULES: every number must come from, or be "
    "directly derivable by simple arithmetic from, the input pack. Never invent "
    "figures, guidance, or quotes. If a required metric is absent, write 'n/a'. "
    "No first person, no hype, no emojis."
)


def format_pack(pack: dict[str, Any]) -> str:
    """Render an input pack as a compact, readable text block for the user turn."""
    lines = [
        f"Company: {pack.get('company')} ({pack.get('ticker')})",
        f"Period: {pack.get('period')}",
        f"Reporting unit: {pack.get('currency', 'USD')} {pack.get('unit', '')}".strip(),
        "",
        "Metrics (value | prior-year value):",
    ]
    for name, m in (pack.get("metrics") or {}).items():
        if isinstance(m, dict):
            val = m.get("value", "n/a")
            prior = m.get("prior_year_value", "n/a")
            lines.append(f"  - {name}: {val} | {prior}")
        else:
            lines.append(f"  - {name}: {m}")
    if pack.get("segments"):
        lines.append("")
        lines.append("Segments (value | prior-year value):")
        for name, m in pack["segments"].items():
            if isinstance(m, dict):
                lines.append(
                    f"  - {name}: {m.get('value', 'n/a')} | {m.get('prior_year_value', 'n/a')}"
                )
            else:
                lines.append(f"  - {name}: {m}")
    if pack.get("notes"):
        lines.append("")
        lines.append(f"Notes: {pack['notes']}")
    return "\n".join(lines)


def build_messages(pack: dict[str, Any]) -> list[dict[str, str]]:
    """The canonical [system, user] message list for one input pack."""
    user = (
        "Write the quarterly earnings commentary for the following input pack.\n\n"
        + format_pack(pack)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# ---------- I/O ----------
def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def load_thresholds() -> dict[str, Any]:
    return load_yaml(CONFIG / "eval_thresholds.yaml")
