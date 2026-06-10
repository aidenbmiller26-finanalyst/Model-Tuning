"""Pull public quarterly fundamentals -> structured input packs.

Primary source: SEC EDGAR XBRL companyfacts (key-free; requires a descriptive
User-Agent per SEC policy). Use --demo to emit hand-built sample packs so the rest
of the pipeline is runnable without hitting the network.

Output: one JSON file per ticker/period in --out, named {TICKER}_{PERIOD}.json,
matching the schema in config/style_spec.md.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import requests

# SEC asks for a UA identifying the requester. Override via --user-agent.
DEFAULT_UA = "fin-analyst-tune research (happystation991@gmail.com)"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

# us-gaap concepts we try, in priority order, mapped to our metric names.
CONCEPTS: dict[str, list[str]] = {
    "Revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ],
    "Gross Profit": ["GrossProfit"],
    "Operating Income": ["OperatingIncomeLoss"],
    "Net Income": ["NetIncomeLoss"],
    "Diluted EPS": ["EarningsPerShareDiluted"],
}


def _session(ua: str) -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
    return s


def _ticker_to_cik(sess: requests.Session) -> dict[str, int]:
    data = sess.get(TICKERS_URL, timeout=30).json()
    return {row["ticker"].upper(): int(row["cik_str"]) for row in data.values()}


def _quarterly_points(units: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten USD/USD-per-share unit arrays, keeping ~quarterly (10-Q/10-K) points."""
    points: list[dict[str, Any]] = []
    for unit_key, arr in units.items():
        for p in arr:
            if "end" not in p or p.get("val") is None:
                continue
            points.append(
                {
                    "end": p["end"],
                    "start": p.get("start"),
                    "val": p["val"],
                    "fy": p.get("fy"),
                    "fp": p.get("fp"),
                    "form": p.get("form"),
                    "unit": unit_key,
                }
            )
    points.sort(key=lambda x: x["end"])
    return points


def _pick_concept(facts: dict[str, Any], names: list[str]) -> list[dict[str, Any]] | None:
    gaap = facts.get("facts", {}).get("us-gaap", {})
    for name in names:
        if name in gaap:
            return _quarterly_points(gaap[name]["units"])
    return None


def _latest_and_prior(points: list[dict[str, Any]]) -> tuple[Any, Any]:
    """Latest reported value, and the value ~1 year earlier (same fiscal period)."""
    if not points:
        return None, None
    latest = points[-1]
    fp = latest.get("fp")
    prior = None
    for p in reversed(points[:-1]):
        # same fiscal period one year back if labelled; else first earlier point.
        if fp and p.get("fp") == fp and p.get("fy") == (latest.get("fy") or 0) - 1:
            prior = p
            break
    if prior is None and len(points) > 4:
        prior = points[-5]  # heuristic: 4 quarters back
    return latest["val"], (prior["val"] if prior else None)


def fetch_pack(ticker: str, sess: requests.Session, cik_map: dict[str, int]) -> dict[str, Any]:
    ticker = ticker.upper()
    if ticker not in cik_map:
        raise ValueError(f"Unknown ticker {ticker} (not in SEC company_tickers list)")
    facts = sess.get(FACTS_URL.format(cik=cik_map[ticker]), timeout=30).json()
    company = facts.get("entityName", ticker)

    metrics: dict[str, Any] = {}
    period_end = None
    for metric_name, concept_names in CONCEPTS.items():
        pts = _pick_concept(facts, concept_names)
        if not pts:
            metrics[metric_name] = {"value": "n/a", "prior_year_value": "n/a"}
            continue
        val, prior = _latest_and_prior(pts)
        metrics[metric_name] = {
            "value": val if val is not None else "n/a",
            "prior_year_value": prior if prior is not None else "n/a",
        }
        period_end = period_end or pts[-1]["end"]

    period = _period_label(period_end)
    return {
        "ticker": ticker,
        "company": company,
        "period": period,
        "currency": "USD",
        "unit": "USD (as reported)",
        "metrics": metrics,
        "segments": {},
        "notes": "",
        "_source": "SEC EDGAR companyfacts",
        "_period_end": period_end,
    }


def _period_label(end: str | None) -> str:
    if not end:
        return "latest"
    m = re.match(r"(\d{4})-(\d{2})", end)
    if not m:
        return end
    year, month = int(m.group(1)), int(m.group(2))
    q = (month - 1) // 3 + 1
    return f"{year} Q{q}"


def _demo_packs() -> list[dict[str, Any]]:
    return [
        {
            "ticker": "DEMO",
            "company": "Demo Industries Inc.",
            "period": "2024 Q4",
            "currency": "USD",
            "unit": "USD millions",
            "metrics": {
                "Revenue": {"value": 1240, "prior_year_value": 1118},
                "Gross Profit": {"value": 545, "prior_year_value": 470},
                "Operating Income": {"value": 232, "prior_year_value": 205},
                "Net Income": {"value": 181, "prior_year_value": 150},
                "Diluted EPS": {"value": 1.42, "prior_year_value": 1.18},
            },
            "segments": {
                "Cloud": {"value": 690, "prior_year_value": 560},
                "Hardware": {"value": 550, "prior_year_value": 558},
            },
            "notes": "Cloud growth offset flat hardware; FX a modest headwind.",
            "_source": "demo",
        },
        {
            "ticker": "ACME",
            "company": "Acme Foods Corp.",
            "period": "2024 Q3",
            "currency": "USD",
            "unit": "USD millions",
            "metrics": {
                "Revenue": {"value": 3820, "prior_year_value": 3960},
                "Gross Profit": {"value": 1190, "prior_year_value": 1290},
                "Operating Income": {"value": 410, "prior_year_value": 505},
                "Net Income": {"value": 295, "prior_year_value": 372},
                "Diluted EPS": {"value": 0.88, "prior_year_value": 1.10},
            },
            "segments": {},
            "notes": "Volume soft on price elasticity; input-cost inflation easing.",
            "_source": "demo",
        },
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tickers", nargs="*", default=[], help="e.g. AAPL MSFT NVDA")
    ap.add_argument("--out", default="data/input_packs")
    ap.add_argument("--demo", action="store_true", help="emit sample packs, no network")
    ap.add_argument("--user-agent", default=DEFAULT_UA)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    packs: list[dict[str, Any]] = []

    if args.demo:
        packs = _demo_packs()
    else:
        if not args.tickers:
            ap.error("provide --tickers or use --demo")
        sess = _session(args.user_agent)
        cik_map = _ticker_to_cik(sess)
        for t in args.tickers:
            try:
                packs.append(fetch_pack(t, sess, cik_map))
                time.sleep(0.2)  # be polite to SEC
            except Exception as e:  # noqa: BLE001
                print(f"  ! {t}: {e}")

    for pack in packs:
        period = pack["period"].replace(" ", "")
        fp = out / f"{pack['ticker']}_{period}.json"
        fp.write_text(json.dumps(pack, indent=2, ensure_ascii=False))
        print(f"  wrote {fp}")
    print(f"Done: {len(packs)} input pack(s).")


if __name__ == "__main__":
    main()
