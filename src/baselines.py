"""Generate the two comparison arms over the held-out test set:
  - base   : base Qwen (MLX), strong prompt, NO fine-tuning
  - frontier: Claude (the realistic deploy-target frontier model)

Writes reports/baseline.json:
  {"base_model":..., "frontier_model":..., "items":[{pack, gold, base, frontier}, ...]}

This is the input to the BASELINE GATE in run_eval. If base already clears the gate,
do not fine-tune.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import build_messages, iter_jsonl, load_thresholds
from .mlx_infer import predict_over


def _frontier_predict(packs, model: str) -> list[str]:
    import anthropic
    client = anthropic.Anthropic()
    out = []
    for i, pack in enumerate(packs, 1):
        print(f"  [frontier] generating {i}/{len(packs)} ({pack['ticker']} {pack['period']})")
        msgs = build_messages(pack)
        resp = client.messages.create(
            model=model, max_tokens=1200,
            system=msgs[0]["content"],
            messages=[{"role": "user", "content": msgs[1]["content"]}],
        )
        out.append(resp.content[0].text.strip())
    return out


def main() -> None:
    th = load_thresholds()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/mlx/test_meta.jsonl")
    ap.add_argument("--out", default="reports/baseline.json")
    ap.add_argument("--base-model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    ap.add_argument("--frontier-model", default=th["frontier_model"])
    ap.add_argument("--skip-frontier", action="store_true",
                    help="only run the local base arm (e.g. no API key)")
    args = ap.parse_args()

    meta = list(iter_jsonl(args.data))
    packs = [m["pack"] for m in meta]
    golds = [m["report"] for m in meta]
    print(f"Test items: {len(packs)}")

    print("== Base Qwen (MLX) ==")
    base_preds = predict_over(packs, model=args.base_model)

    if args.skip_frontier:
        frontier_preds = [""] * len(packs)
    else:
        print(f"== Frontier ({args.frontier_model}) ==")
        frontier_preds = _frontier_predict(packs, args.frontier_model)

    items = [
        {"pack": p, "gold": g, "base": b, "frontier": f}
        for p, g, b, f in zip(packs, golds, base_preds, frontier_preds)
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"base_model": args.base_model, "frontier_model": args.frontier_model,
         "items": items}, indent=2, ensure_ascii=False))
    print(f"Wrote {out} ({len(items)} items).")


if __name__ == "__main__":
    main()
