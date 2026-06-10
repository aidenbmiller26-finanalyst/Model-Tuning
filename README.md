<h1 align="center">📈 Fin-Analyst-Tune</h1>

<p align="center">
  <strong>A local, Apple-Silicon QLoRA pipeline that fine-tunes a small open model to write
  analyst-style earnings commentary — but only when an honest baseline proves it's worth it.</strong>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.12-blue.svg">
  <img alt="MLX" src="https://img.shields.io/badge/framework-Apple%20MLX-black.svg">
  <img alt="Platform" src="https://img.shields.io/badge/platform-Apple%20Silicon-lightgrey.svg">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green.svg">
  <img alt="Status" src="https://img.shields.io/badge/status-research-orange.svg">
</p>

---

## What it does

Given a **structured input pack** of one company's quarterly financials, the model writes
neutral, sell-side **earnings commentary** in a fixed house format — runnable entirely
**on your Mac** (no GPU, no per-call API cost).

The project's real subject is **discipline**: fine-tuning is the *last* step, gated behind a
pre-registered evaluation. If a well-prompted base model already clears the bar, the pipeline
tells you **not to fine-tune at all.**

### Demo — input pack → generated report

<table>
<tr><th>Input pack (excerpt)</th><th>Generated commentary (base Qwen-7B, MLX)</th></tr>
<tr valign="top">
<td>

```jsonc
{
  "ticker": "DEMO",
  "company": "Demo Industries Inc.",
  "period": "2024 Q4",
  "unit": "USD millions",
  "metrics": {
    "Revenue":   {"value": 1240, "prior_year_value": 1118},
    "Net Income":{"value": 181,  "prior_year_value": 150},
    "Diluted EPS":{"value": 1.42,"prior_year_value": 1.18}
  },
  "segments": {
    "Cloud":   {"value": 690, "prior_year_value": 560},
    "Hardware":{"value": 550, "prior_year_value": 558}
  }
}
```

</td>
<td>

> ## Headline
> Demo Industries posted 10.9% revenue growth to $1,240M, led by Cloud strength.
>
> ## Quarter Highlights
> - Revenue rose 10.9% YoY to $1,240M.
> - Cloud grew 23.2% YoY to $690M.
> - Hardware slipped 1.4% YoY to $550M.
> - Diluted EPS increased 20.3% to $1.42.
>
> ## Key Metrics
> | Metric | Value | YoY |
> |---|---|---|
> | Revenue | $1,240M | 10.9% |
> | Diluted EPS | $1.42 | 20.3% |
>
> *…Outlook & Risks…*

</td>
</tr>
</table>

> Every number in the report is checked against the pack — **invented figures are flagged
> automatically** (see [number grounding](src/eval/metrics.py)).

---

## The one rule: fine-tune only when justified

```
curate data ──► define eval bar ──► BASELINE GATE ──► (only if it fails) ──► QLoRA ──► re-benchmark
                                          │
                                          └─► base model already passes?  STOP. Prompting wins.
```

Fine-tuning here is justified by **format reliability + local/zero-cost inference** (the data is
public), so we *prove* it rather than assume it. The fine-tuned model must **beat the base model**
and stay **competitive with Claude** on a held-out test set, or [the project isn't done](config/eval_thresholds.yaml).

---

## Prerequisites

| Requirement | Notes |
|---|---|
| **macOS on Apple Silicon** | M-series chip; uses Apple MLX. (Verified on M4, 16 GB.) |
| **[uv](https://docs.astral.sh/uv/)** | Manages the Python 3.12 environment. |
| **~6 GB free disk** | For the 4-bit Qwen2.5-7B weights. |
| **`ANTHROPIC_API_KEY`** *(optional)* | Only for the Claude frontier baseline + LLM-as-judge. Local model, ingest, and deterministic metrics work without it. |

> **Not on a Mac?** This pipeline is MLX-specific. On an NVIDIA GPU you'd swap the trainer for
> Unsloth/PEFT — the data, eval harness, and discipline carry over unchanged.

## Installation

```bash
git clone <your-repo-url> && cd "Model Tuning"
uv venv --python 3.12
uv pip install -e .
cp .env.example .env        # then add your ANTHROPIC_API_KEY (optional)
```

## Quickstart

```bash
# 1. Pull public financials -> input packs (or use --demo for samples, no network)
uv run python -m src.ingest --tickers AAPL MSFT NVDA --out data/input_packs

# 2. Hand-author gold reports — this LOCKS the house style (curate ruthlessly)
uv run python -m src.author --packs data/input_packs --out data/pairs/gold.jsonl

# 3. Build MLX train/valid/test splits (test is held out, leakage-checked)
uv run python -m src.build_dataset --pairs data/pairs/gold.jsonl --out data/mlx

# 4. BASELINE GATE — base Qwen + Claude on the test set; may say "don't fine-tune"
uv run python -m src.baselines --data data/mlx/test_meta.jsonl --out reports/baseline.json
uv run python -m src.eval.run_eval --scorecard reports/baseline.json

# 5. Train QLoRA (only if the gate says go)
uv run python -m mlx_lm lora --config config/lora_qwen7b.yaml

# 6. Final 3-way scorecard: tuned vs base vs Claude
uv run python -m src.eval.run_eval --adapter adapters --baseline reports/baseline.json \
    --out reports/final.md

# 7. Generate a report with the trained adapter
uv run python -m src.generate_report --pack data/input_packs/DEMO_2024Q4.json --adapter adapters
```

> **Performance:** QLoRA on Qwen2.5-7B-4bit peaks at **~6 GB** on a 16 GB M4
> (batch 1, seq 2048, grad-checkpointing). Memory knobs live in
> [`config/lora_qwen7b.yaml`](config/lora_qwen7b.yaml); a 3B model is the fallback.

---

## Project layout

| Path | Purpose |
|------|---------|
| [`config/style_spec.md`](config/style_spec.md) | The house-style definition (sections, tone, hard rules) |
| [`config/eval_thresholds.yaml`](config/eval_thresholds.yaml) | Pre-registered pass bar + gate |
| [`config/lora_qwen7b.yaml`](config/lora_qwen7b.yaml) | `mlx_lm.lora` training config |
| [`src/ingest.py`](src/ingest.py) | Public financials (SEC EDGAR) → input packs |
| [`src/author.py`](src/author.py) | CLI to hand-write gold reports |
| [`src/build_dataset.py`](src/build_dataset.py) | Pairs → MLX chat JSONL splits (+ leakage check) |
| [`src/eval/metrics.py`](src/eval/metrics.py) | Deterministic: format adherence + number grounding |
| [`src/eval/judge.py`](src/eval/judge.py) | Claude LLM-as-judge (rubric + pairwise) |
| [`src/eval/run_eval.py`](src/eval/run_eval.py) | Run a model → scorecard + verdict |
| [`src/baselines.py`](src/baselines.py) | Base Qwen + Claude over the test set |
| [`src/generate_report.py`](src/generate_report.py) | Inference with the trained adapter |

---

## License & security

- **License:** [MIT](LICENSE).
- **Security:** see [SECURITY.md](SECURITY.md) for private vulnerability reporting and
  secret-handling guidance. Never commit `.env` or API keys; keep public data only in `data/`.
