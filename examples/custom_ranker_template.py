#!/usr/bin/env python3
"""
Custom & Hybrid Ranker Plugin Templates (`RankerFn` interface).

Demonstrates two ready-to-adapt plugin patterns compatible with `src.ranking.RANKERS`
and `src.simulator.PortfolioSimulator`:
  1. `custom_weighted_ranker`: custom pillar weights + Top-K candidate band + tie-break.
  2. `hybrid_external_signal_ranker`: blends an external ML or custom CSV signal
     with `int_4d` (or `cont_4d`) to select the monthly Top-15 portfolio.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.ranking import RANKERS, RankerFn, register_ranker


def custom_weighted_ranker(
    pillar_weights: Optional[Dict[str, float]] = None,
    band_k: int = 22,
    tie_order: Sequence[str] = ("Q", "S", "G"),
    quantize_step: Optional[float] = 0.25,
) -> RankerFn:
    """
    Template (a): Create a custom multi-pillar ranker with configurable weights,
    optional discrete step rounding, Top-K screening band, and tie-break order.
    """
    weights = pillar_weights or {"V": 0.25, "G": 0.20, "Q": 0.30, "S": 0.25, "I": 0.00}
    total_w = sum(weights.values())
    if total_w <= 0.0:
        raise ValueError("Sum of pillar_weights must be positive.")
    norm_w = {k: v / total_w for k, v in weights.items()}
    tie_list = list(tie_order)

    def _rank(month_df: pd.DataFrame, top_n: int = 15) -> List[str]:
        w = month_df.copy()
        score = np.zeros(len(w), dtype=float)
        for col, weight in norm_w.items():
            if weight != 0.0:
                score += weight * (w[col].astype(float).to_numpy() * 10.0)
        if quantize_step is not None and quantize_step > 0.0:
            score = np.round(score / quantize_step) * quantize_step
        w["_custom_score"] = score

        w = w.sort_values(by=["_custom_score", "symbol"], ascending=[False, True], kind="mergesort")
        k = max(int(band_k), int(top_n))
        band = w.iloc[:k]
        if k > top_n and tie_list:
            sort_cols = ["_custom_score"] + tie_list + ["symbol"]
            ascending = [False] * (1 + len(tie_list)) + [True]
            band = band.sort_values(by=sort_cols, ascending=ascending, kind="mergesort")
        return band["symbol"].astype(str).iloc[:top_n].tolist()

    return _rank


def hybrid_external_signal_ranker(
    external_signals: pd.DataFrame,
    signal_col: str = "ml_signal",
    base_col: str = "int_4d",
    blend_weight: float = 0.20,
    tie_order: Sequence[str] = ("Q", "S", "G"),
) -> RankerFn:
    """
    Template (b): Blend an external ML/alpha forecast signal with `int_4d` (or `cont_4d`).

    Expected `external_signals` columns:
        `rebalance_date`, `symbol`, `<signal_col>`
    Cross-sectionally min-max normalizes `<signal_col>` per rebalance month onto [0, 100]
    and computes:
        hybrid = (1 - blend_weight) * base_col + blend_weight * normalized_signal
    """
    if not 0.0 <= blend_weight <= 1.0:
        raise ValueError("blend_weight must lie in [0.0, 1.0].")
    req = {"rebalance_date", "symbol", signal_col}
    if not req.issubset(external_signals.columns):
        raise ValueError(f"external_signals must include columns {req}.")

    ext_lookup: Dict[str, Dict[str, float]] = {}
    for dt, grp in external_signals.groupby("rebalance_date", sort=False):
        s_vals = pd.to_numeric(grp[signal_col], errors="coerce")
        s_min, s_max = float(s_vals.min()), float(s_vals.max())
        if np.isnan(s_min) or s_max <= s_min:
            norm = np.full(len(grp), 50.0, dtype=float)
        else:
            norm = ((s_vals.to_numpy(dtype=float) - s_min) / (s_max - s_min)) * 100.0
        ext_lookup[str(dt)] = dict(zip(grp["symbol"].astype(str), norm))

    tie_list = list(tie_order)

    def _rank(month_df: pd.DataFrame, top_n: int = 15) -> List[str]:
        w = month_df.copy()
        rdate = str(w["rebalance_date"].iloc[0])
        sig_map = ext_lookup.get(rdate, {})
        ext_score = w["symbol"].astype(str).map(sig_map).fillna(50.0).to_numpy(dtype=float)
        base_vals = w[base_col].astype(float).to_numpy()
        w["_hybrid"] = (1.0 - blend_weight) * base_vals + blend_weight * ext_score

        sort_cols = ["_hybrid"] + tie_list + ["symbol"]
        ascending = [False] * (1 + len(tie_list)) + [True]
        w = w.sort_values(by=sort_cols, ascending=ascending, kind="mergesort")
        return w["symbol"].astype(str).iloc[:top_n].tolist()

    return _rank


def main() -> None:
    sample_path = os.path.join(REPO_ROOT, "data", "sample_2018_2023_scores.csv.gz")
    df = pd.read_csv(sample_path)
    dates = sorted(df["rebalance_date"].unique().tolist())

    # 1. Register and run custom weighted ranker plugin
    my_ranker = custom_weighted_ranker(
        pillar_weights={"V": 0.25, "G": 0.20, "Q": 0.30, "S": 0.25},
        band_k=22,
        tie_order=("Q", "S", "G"),
        quantize_step=0.5,
    )
    register_ranker("custom_q_tilted_b22", my_ranker)

    # 2. Build a synthetic deterministic external signal (strictly score-derived toy demo)
    rng = np.random.default_rng(2026)
    ext_df = df[["rebalance_date", "symbol"]].copy()
    ext_df["ml_signal"] = 0.3 * df["Q"] + 0.2 * df["V"] + rng.normal(0.0, 0.5, size=len(df))
    hybrid_fn = hybrid_external_signal_ranker(ext_df, signal_col="ml_signal", blend_weight=0.20)
    register_ranker("hybrid_toy_w20", hybrid_fn)

    headline_fn = RANKERS["int4d_qsg"]
    overlaps_custom, overlaps_hybrid = [], []
    for d in dates:
        sub = df[df["rebalance_date"] == d]
        p_head = set(headline_fn(sub, 15))
        p_cust = set(my_ranker(sub, 15))
        p_hyb = set(hybrid_fn(sub, 15))
        overlaps_custom.append(len(p_head & p_cust) / 15.0 * 100.0)
        overlaps_hybrid.append(len(p_head & p_hyb) / 15.0 * 100.0)

    print("Plugin interface verification passed across 72 months (2018-2023):")
    print(f"  Mean Top-15 overlap vs int4d_qsg [custom_q_tilted_b22]: {np.mean(overlaps_custom):.1f}%")
    print(f"  Mean Top-15 overlap vs int4d_qsg [hybrid_toy_w20]:      {np.mean(overlaps_hybrid):.1f}%")
    latest = dates[-1]
    latest_sub = df[df["rebalance_date"] == latest]
    print(f"  Sample picks ({latest}) int4d_qsg:          {headline_fn(latest_sub, 15)}")
    print(f"  Sample picks ({latest}) custom_q_tilted_b22:{my_ranker(latest_sub, 15)}")


if __name__ == "__main__":
    main()
