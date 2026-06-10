# House Style Spec — Quarterly Earnings Commentary

This file is the single source of truth for the target output. Both the gold exemplars
(`src/author.py`) and the deterministic eval (`src/eval/metrics.py`) reference it. If
you change the format, change it here first, then update the metrics' required-section
list to match.

## Output: a Markdown report with exactly these sections, in order

1. `## Headline` — one sentence, ≤ 30 words. The single most important takeaway.
2. `## Quarter Highlights` — 3–5 bullets. Each cites a metric and its YoY/QoQ move.
3. `## Key Metrics` — a Markdown table with columns: Metric | Value | YoY. Rows must
   include at least Revenue, EPS, and Gross/Operating Margin where available.
4. `## Outlook` — 2–4 sentences. Forward-looking read; clearly hedged, not a prediction
   stated as fact.
5. `## Risks` — 2–3 bullets naming concrete risks grounded in the data or sector.

## Length
- Whole report: **180–450 words.** Tight, no filler.

## Tone
- Neutral, professional sell-side analyst voice. No hype, no first person, no emojis.
- Active voice. Specific over vague ("revenue rose 11% YoY", not "revenue grew nicely").

## HARD RULES (these are what fine-tuning must make reliable)
- **Every number that appears in the report must come from, or be directly derivable
  from, the input pack.** No invented figures. Derivable = simple arithmetic on pack
  fields (e.g. a YoY % computed from two pack values, a margin = income / revenue).
- Do not state guidance or management quotes unless they are present in the input pack.
- If a required metric is absent from the pack, write "n/a" in the table rather than
  guessing.
- Round consistently: currency to the pack's scale (e.g. $ millions), percentages to
  one decimal.

## Input pack (what the model is given)
A JSON object with: `ticker`, `company`, `period` (e.g. "2024 Q4"), `currency`,
`unit` (e.g. "USD millions"), `metrics` (dict of name → {value, prior_year_value}),
and optional `segments` and `notes`. See `data/input_packs/` for examples.
