"""Curated pairs -> MLX chat-format splits.

Writes to --out:
  train.jsonl / valid.jsonl / test.jsonl   # {"messages": [...]}  for mlx_lm.lora
  test_meta.jsonl                          # {"pack","report"} aligned to test.jsonl,
                                           # so eval can check number grounding vs the pack.

The test split is held out and never used in training. Splitting is deterministic
(seeded shuffle) and deduped by ticker+period so the same company/quarter can't leak
across splits.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

from .common import build_messages, iter_jsonl, write_jsonl


def _to_mlx(pair: dict[str, Any]) -> dict[str, Any]:
    msgs = build_messages(pair["pack"])
    msgs.append({"role": "assistant", "content": pair["report"]})
    return {"messages": msgs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", default="data/pairs/gold.jsonl")
    ap.add_argument("--out", default="data/mlx")
    ap.add_argument("--valid-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # Dedup by key (keep last authored version).
    by_key: dict[str, dict[str, Any]] = {}
    for pair in iter_jsonl(args.pairs):
        by_key[f"{pair['pack']['ticker']}_{pair['pack']['period']}"] = pair
    pairs = list(by_key.values())

    n = len(pairs)
    if n < 6:
        print(f"WARNING: only {n} pairs — too few for a meaningful split/eval. "
              "Author more before trusting results.")
    random.Random(args.seed).shuffle(pairs)

    n_test = max(1, round(n * args.test_frac)) if n else 0
    n_valid = max(1, round(n * args.valid_frac)) if n else 0
    test = pairs[:n_test]
    valid = pairs[n_test:n_test + n_valid]
    train = pairs[n_test + n_valid:]

    out = Path(args.out)
    write_jsonl(out / "train.jsonl", [_to_mlx(p) for p in train])
    write_jsonl(out / "valid.jsonl", [_to_mlx(p) for p in valid])
    write_jsonl(out / "test.jsonl", [_to_mlx(p) for p in test])
    # Aligned metadata for eval (pack carries the ground-truth numbers).
    write_jsonl(out / "test_meta.jsonl",
                [{"pack": p["pack"], "report": p["report"]} for p in test])

    # Leakage check.
    keys = lambda rows: {f"{p['pack']['ticker']}_{p['pack']['period']}" for p in rows}
    assert not (keys(train) & keys(test)), "LEAKAGE: train/test overlap"
    assert not (keys(valid) & keys(test)), "LEAKAGE: valid/test overlap"

    print(f"train={len(train)} valid={len(valid)} test={len(test)}  -> {out}")
    print("Leakage check passed (no shared ticker/period across splits).")


if __name__ == "__main__":
    main()
