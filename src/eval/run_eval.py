"""Scorecard + go/no-go gate.

Two modes:

  GATE (before training):
    python -m src.eval.run_eval --scorecard reports/baseline.json
  Scores the base and frontier arms; prints whether the base model (prompted) already
  clears the gate. If it does -> DO NOT fine-tune.

  FINAL (after training):
    python -m src.eval.run_eval --adapter adapters --baseline reports/baseline.json \
        --out reports/final.md
  Generates the tuned arm over the same test packs, scores all three arms, runs
  pairwise judging (tuned vs base, tuned vs frontier), and checks the full bar.

--no-judge runs deterministic metrics only (no API key needed).
"""
from __future__ import annotations

import argparse
import json
import statistics as stats
from pathlib import Path
from typing import Any

from ..common import load_thresholds
from .metrics import score_deterministic


def _agg_deterministic(packs, preds) -> dict[str, float]:
    fmt, hallu = [], []
    for pack, pred in zip(packs, preds):
        d = score_deterministic(pred, pack)
        fmt.append(1.0 if d["format"]["passed"] else 0.0)
        hallu.append(d["grounding"]["hallucinated_rate"])
    return {
        "format_adherence": round(stats.mean(fmt), 3) if fmt else 0.0,
        "hallucinated_rate": round(stats.mean(hallu), 4) if hallu else 0.0,
    }


def _judge_means(packs, preds) -> float:
    from .judge import score_single
    means = [score_single(p, pred)["mean"] for p, pred in zip(packs, preds)]
    return round(stats.mean(means), 3) if means else 0.0


def _arm_report(name, packs, preds, use_judge) -> dict[str, Any]:
    r = {"arm": name, **_agg_deterministic(packs, preds)}
    if use_judge:
        r["judge_mean"] = _judge_means(packs, preds)
    return r


def _fmt_row(r: dict[str, Any]) -> str:
    jm = r.get("judge_mean", "—")
    return f"| {r['arm']:<9} | {r['format_adherence']:.2f} | {r['hallucinated_rate']:.3f} | {jm} |"


def _gate(base: dict[str, Any], th: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons = []
    if base["format_adherence"] < th["gate_format_adherence_min"]:
        reasons.append(f"format {base['format_adherence']:.2f} < {th['gate_format_adherence_min']}")
    if base["hallucinated_rate"] > th["gate_hallucinated_number_rate_max"]:
        reasons.append(f"hallucinated {base['hallucinated_rate']:.3f} > {th['gate_hallucinated_number_rate_max']}")
    if "judge_mean" in base and base["judge_mean"] < th["gate_judge_min_mean"]:
        reasons.append(f"judge {base['judge_mean']} < {th['gate_judge_min_mean']}")
    base_clears = not reasons
    return base_clears, reasons


def _load_baseline(path: str):
    data = json.loads(Path(path).read_text())
    items = data["items"]
    packs = [it["pack"] for it in items]
    return data, packs, items


def main() -> None:
    th = load_thresholds()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scorecard", help="baseline.json -> GATE mode")
    ap.add_argument("--baseline", help="baseline.json -> FINAL mode (with --adapter)")
    ap.add_argument("--adapter", help="adapter path for the tuned arm (FINAL mode)")
    ap.add_argument("--base-model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    ap.add_argument("--data", default="data/mlx/test_meta.jsonl")
    ap.add_argument("--out", default="reports/scorecard.md")
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()
    use_judge = not args.no_judge

    lines = ["# Eval scorecard", "",
             "| arm | format | hallu | judge |", "|---|---|---|---|"]

    if args.scorecard:  # ---- GATE MODE ----
        _, packs, items = _load_baseline(args.scorecard)
        base = _arm_report("base", packs, [it["base"] for it in items], use_judge)
        rows = [base]
        if any(it.get("frontier") for it in items):
            rows.append(_arm_report("frontier", packs,
                                    [it["frontier"] for it in items], use_judge))
        for r in rows:
            lines.append(_fmt_row(r))
        clears, reasons = _gate(base, th)
        verdict = ("BASE CLEARS THE GATE -> DO NOT FINE-TUNE (prompting wins)."
                   if clears else
                   "BASE FAILS THE GATE -> fine-tuning is justified. Reasons: "
                   + "; ".join(reasons))
        lines += ["", "## Gate verdict", "", verdict]

    elif args.baseline and args.adapter:  # ---- FINAL MODE ----
        from ..mlx_infer import predict_over
        _, packs, items = _load_baseline(args.baseline)
        print("== Tuned arm (base + adapter) ==")
        tuned = predict_over(packs, model=args.base_model, adapter_path=args.adapter)
        base_preds = [it["base"] for it in items]
        front_preds = [it["frontier"] for it in items]

        rows = [_arm_report("tuned", packs, tuned, use_judge),
                _arm_report("base", packs, base_preds, use_judge),
                _arm_report("frontier", packs, front_preds, use_judge)]
        for r in rows:
            lines.append(_fmt_row(r))

        checks = []
        tuned_r = rows[0]
        checks.append(("format >= min", tuned_r["format_adherence"] >= th["format_adherence_min"]))
        checks.append(("hallu <= max", tuned_r["hallucinated_rate"] <= th["hallucinated_number_rate_max"]))
        if use_judge:
            from .judge import pairwise
            wb = stats.mean([pairwise(p, t, b) for p, t, b in zip(packs, tuned, base_preds)])
            wf = stats.mean([pairwise(p, t, f) for p, t, f in zip(packs, tuned, front_preds)
                             if f])
            checks.append((f"winrate vs base {wb:.2f} > {th['winrate_vs_base_min']}",
                           wb > th["winrate_vs_base_min"]))
            checks.append((f"winrate vs frontier {wf:.2f} >= {th['winrate_vs_frontier_min']}",
                           wf >= th["winrate_vs_frontier_min"]))
            lines += ["", f"Pairwise win-rate tuned vs base: **{wb:.2f}**",
                      f"Pairwise win-rate tuned vs frontier: **{wf:.2f}**"]
        passed = all(ok for _, ok in checks)
        lines += ["", "## Verdict", ""]
        lines += [f"- {'PASS' if ok else 'FAIL'} — {name}" for name, ok in checks]
        lines += ["", "**PROJECT COMPLETE — beats base, competitive with frontier.**"
                  if passed else
                  "**NOT DONE** — iterate on DATA (curate/expand pairs), then retrain."]
    else:
        ap.error("use --scorecard PATH (gate) or --baseline PATH --adapter PATH (final)")

    text = "\n".join(lines)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text + "\n")
    print("\n" + text + f"\n\n(wrote {args.out})")


if __name__ == "__main__":
    main()
