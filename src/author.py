"""Hand-author gold reports against input packs -> curated pairs JSONL.

For each input pack lacking a pair, opens $EDITOR pre-filled with the rendered pack
(as reference comments) and the required section skeleton. You write the gold report
in the house style; on save it is appended to --out as {"pack": ..., "report": ...}.

This is where ruthless curation happens: write ~20-30 truly consistent exemplars
first, then grow toward ~100. Quality over volume.

Optional --draft uses Claude to PRE-FILL a first draft for you to edit (human still
curates). Off by default; needs ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .common import REQUIRED_SECTIONS, build_messages, format_pack, iter_jsonl

SKELETON = "\n\n".join(f"## {s}\n" for s in REQUIRED_SECTIONS)


def _existing_keys(out: Path) -> set[str]:
    if not out.exists():
        return set()
    return {f"{r['pack']['ticker']}_{r['pack']['period']}" for r in iter_jsonl(out)}


def _claude_draft(pack: dict[str, Any]) -> str:
    try:
        import anthropic
    except ImportError:
        print("  (anthropic not installed; skipping draft)", file=sys.stderr)
        return SKELETON
    msgs = build_messages(pack)
    client = anthropic.Anthropic()
    resp = client.messages.create(
        model="claude-opus-4-8",
        max_tokens=1500,
        system=msgs[0]["content"],
        messages=[{"role": "user", "content": msgs[1]["content"]}],
    )
    return resp.content[0].text


def _edit(pack: dict[str, Any], prefill: str) -> str:
    editor = os.environ.get("EDITOR", "nano")
    ref = "\n".join("# " + line for line in format_pack(pack).splitlines())
    header = (
        f"# === Authoring gold report for {pack['ticker']} {pack['period']} ===\n"
        f"# Lines starting with '#' are stripped on save. Reference pack below.\n"
        f"{ref}\n"
        f"# === Write the report under this line ===\n"
    )
    with tempfile.NamedTemporaryFile("w+", suffix=".md", delete=False) as tf:
        tf.write(header + prefill)
        tmp = tf.name
    subprocess.call([editor, tmp])
    text = Path(tmp).read_text()
    Path(tmp).unlink(missing_ok=True)
    body = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    return body.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packs", default="data/input_packs")
    ap.add_argument("--out", default="data/pairs/gold.jsonl")
    ap.add_argument("--draft", action="store_true", help="pre-fill via Claude (you edit)")
    args = ap.parse_args()

    out = Path(args.out)
    pack_files = sorted(Path(args.packs).glob("*.json"))
    done = _existing_keys(out)

    for pf in pack_files:
        pack = json.loads(pf.read_text())
        key = f"{pack['ticker']}_{pack['period']}"
        if key in done:
            print(f"  skip {key} (already authored)")
            continue
        print(f"\n=== {key} ===")
        prefill = _claude_draft(pack) if args.draft else SKELETON
        report = _edit(pack, prefill)
        if len(report.split()) < 50:
            print("  (empty/short report — skipped, not saved)")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "a") as f:
            f.write(json.dumps({"pack": pack, "report": report}, ensure_ascii=False) + "\n")
        print(f"  saved {key} -> {out}")


if __name__ == "__main__":
    main()
