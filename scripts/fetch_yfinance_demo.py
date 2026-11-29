#!/usr/bin/env python3
"""
OPTIONAL PIPELINE SMOKE-TEST HELPER (SURVIVORSHIP-BIASED DEMO ONLY)
====================================================================
WARNING: Yahoo Finance (`yfinance`) EXCLUDES delisted, bankrupt, and acquired
equities (e.g., SIVB, FRC, SBNY, BBBY in `data/sample_2018_2023_scores.csv.gz`).
Any price CSV downloaded by this script carries SEVERE SURVIVORSHIP BIAS and
must NEVER be used to evaluate empirical performance or validate the working
paper's claims. Use it solely to verify the local Bring-Your-Own-Prices (BYOP)
simulation pipeline mechanics. Reproducing the paper's point-in-time results
requires a delisting-inclusive commercial market database.
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SCORES = os.path.join(REPO_ROOT, "data", "sample_2018_2023_scores.csv.gz")
DEFAULT_OUT = os.path.join(REPO_ROOT, "demo_prices_survivorship_biased.csv")

WARNING_BANNER = """
================================================================================
[!] SURVIVORSHIP BIAS WARNING — DEMO / PIPELINE TEST ONLY [!]
================================================================================
Yahoo Finance removes delisted, acquired, and bankrupt companies (including
failed names present in the 2018-2023 score file such as SIVB, FRC, SBNY, BBBY).
Results generated from `demo_prices_survivorship_biased.csv` suffer from severe
survivorship bias and CANNOT reproduce the point-in-time results in the paper.
For rigorous validation, supply delisting-inclusive prices via --prices.
================================================================================
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download survivorship-biased yfinance prices purely for BYOP pipeline testing."
    )
    parser.add_argument("--scores", default=DEFAULT_SCORES, help="Path to sample score CSV.gz.")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output CSV path (gitignored by default).")
    parser.add_argument("--start", default="2017-12-20", help="Download start date (YYYY-MM-DD).")
    parser.add_argument("--end", default="2024-02-01", help="Download end date (YYYY-MM-DD).")
    parser.add_argument(
        "--max-tickers",
        type=int,
        default=0,
        help="Optional cap on unique tickers for fast smoke tests (0 = all unique symbols).",
    )
    args = parser.parse_args()

    print(WARNING_BANNER, flush=True)

    try:
        import yfinance as yf
    except ImportError as exc:
        print(
            "ERROR: Optional package 'yfinance' is not installed. Install it via:\n"
            "  pip install yfinance",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    scores = pd.read_csv(args.scores, usecols=["symbol"])
    symbols = sorted(scores["symbol"].dropna().astype(str).unique().tolist())
    if args.max_tickers and args.max_tickers > 0:
        symbols = symbols[: args.max_tickers]
    print(f"Fetching auto-adjusted daily prices for {len(symbols)} symbols ({args.start} .. {args.end})...", flush=True)

    frames = []
    batch_size = 100
    for start_i in range(0, len(symbols), batch_size):
        batch = symbols[start_i : start_i + batch_size]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = yf.download(
                tickers=batch,
                start=args.start,
                end=args.end,
                auto_adjust=True,
                progress=False,
                threads=True,
                group_by="ticker",
            )
        if data is None or data.empty:
            continue

        if isinstance(data.columns, pd.MultiIndex):
            lvl0 = set(data.columns.get_level_values(0))
            for sym in batch:
                if sym not in lvl0:
                    continue
                sub = data[sym][["Open", "Close"]].dropna()
                if sub.empty:
                    continue
                df_sym = pd.DataFrame(
                    {
                        "date": sub.index.strftime("%Y-%m-%d"),
                        "symbol": sym,
                        "open": sub["Open"].round(6).to_numpy(),
                        "adj_close": sub["Close"].round(6).to_numpy(),
                    }
                )
                frames.append(df_sym)
        else:
            sub = data[["Open", "Close"]].dropna()
            if not sub.empty:
                frames.append(
                    pd.DataFrame(
                        {
                            "date": sub.index.strftime("%Y-%m-%d"),
                            "symbol": batch[0],
                            "open": sub["Open"].round(6).to_numpy(),
                            "adj_close": sub["Close"].round(6).to_numpy(),
                        }
                    )
                )
        print(f"  Processed batch {start_i + len(batch)}/{len(symbols)}", flush=True)

    if not frames:
        raise RuntimeError("No price series retrieved from Yahoo Finance.")

    out_df = pd.concat(frames, ignore_index=True).sort_values(["date", "symbol"], kind="mergesort")
    out_df.to_csv(args.out, index=False)
    downloaded_syms = set(out_df["symbol"].unique())
    missing_syms = sorted(set(symbols) - downloaded_syms)

    print(f"\nSaved {len(out_df):,} rows ({len(downloaded_syms)}/{len(symbols)} symbols) -> {args.out}")
    print(f"Missing/unavailable tickers (typically delisted/acquired): {len(missing_syms)}")
    for check_sym in ("SIVB", "FRC", "SBNY", "BBBY"):
        if check_sym in symbols:
            status = "PRESENT" if check_sym in downloaded_syms else "MISSING (delisted — causes survivorship bias!)"
            print(f"  Audit {check_sym}: {status}")
    print(WARNING_BANNER, flush=True)


if __name__ == "__main__":
    main()
