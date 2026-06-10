"""Generate a report for one input pack using the base model +/- a trained adapter.

  python -m src.generate_report --pack data/input_packs/DEMO_2024Q4.json --adapter adapters
  python -m src.generate_report --pack ... --no-adapter   # base model only
"""
from __future__ import annotations

import argparse
import json

from .mlx_infer import generate_one, load_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", required=True, help="path to an input-pack JSON")
    ap.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    ap.add_argument("--adapter", default="adapters")
    ap.add_argument("--no-adapter", action="store_true", help="base model only")
    ap.add_argument("--max-tokens", type=int, default=900)
    ap.add_argument("--temp", type=float, default=0.3)
    args = ap.parse_args()

    pack = json.loads(open(args.pack).read())
    adapter = None if args.no_adapter else args.adapter
    bundle = load_model(args.model, adapter_path=adapter)
    print(generate_one(bundle, pack, max_tokens=args.max_tokens, temp=args.temp))


if __name__ == "__main__":
    main()
