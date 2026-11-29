"""
Ranking rules, coarse two-stage selectors, and standardized plugin interface.

Plugin Contract
---------------
Any compatible ranker implements:
    rank_fn(month_df: pd.DataFrame, top_n: int = 15) -> list[str]

where `month_df` contains one rebalance date's cross-section with columns:
    symbol, V, G, Q, S, I, int_4d, cont_4d
plus any optional custom/external signal columns injected by downstream plugins.
"""

from __future__ import annotations

import itertools
from typing import Callable, Dict, List, Sequence

import numpy as np
import pandas as pd

RankerFn = Callable[[pd.DataFrame, int], List[str]]

PILLAR_COLS = ("V", "G", "Q", "S")
ALL_PILLAR_COLS = ("V", "G", "Q", "S", "I")


def validate_ranker_output(
    selected: Sequence[str], month_df: pd.DataFrame, top_n: int
) -> List[str]:
    """Ensure selected tickers exist in `month_df`, are unique, and have length <= `top_n`."""
    valid = set(month_df["symbol"].astype(str))
    out: List[str] = []
    seen = set()
    for sym in selected:
        s = str(sym)
        if s in valid and s not in seen:
            out.append(s)
            seen.add(s)
        if len(out) >= top_n:
            break
    return out


def compute_int_4d(df: pd.DataFrame) -> pd.Series:
    """Recompute Eq. (1): floor(((V + G + Q + S) / 4) * 10 + 0.5)."""
    avg = (df["V"] + df["G"] + df["Q"] + df["S"]) / 4.0
    return np.floor(avg * 10.0 + 0.5).astype(int)


def compute_5d_score(df: pd.DataFrame) -> pd.Series:
    """Compute equal 5-pillar integer score floor(((V + G + Q + S + I) / 5) * 10 + 0.5)."""
    avg = (df["V"] + df["G"] + df["Q"] + df["S"] + df["I"]) / 5.0
    return np.floor(avg * 10.0 + 0.5).astype(int)


def make_lexicographic_int_ranker(
    tie_order: Sequence[str] = ("Q", "S", "G"),
    score_col: str = "int_4d",
) -> RankerFn:
    """
    Create a coarse two-stage integer ranker:
      1) Sort descending by integer composite `score_col`.
      2) Break exact integer ties lexicographically by `tie_order` descending,
         with alphabetical `symbol` ascending as the deterministic final tie-breaker.
    """
    tie_list = list(tie_order)

    def _rank(month_df: pd.DataFrame, top_n: int = 15) -> List[str]:
        cols = ["symbol", score_col] + tie_list
        w = month_df[cols].dropna(subset=[score_col]).copy()
        sort_cols = [score_col] + tie_list + ["symbol"]
        ascending = [False] * (1 + len(tie_list)) + [True]
        w = w.sort_values(by=sort_cols, ascending=ascending, kind="mergesort")
        return w["symbol"].astype(str).iloc[:top_n].tolist()

    return _rank


def make_cont_band_ranker(
    band_k: int = 22,
    tie_order: Sequence[str] = ("Q", "S", "G"),
    base_col: str = "cont_4d",
) -> RankerFn:
    """
    Coarse two-stage continuous selector without integer rounding:
      1) Take the top `band_k` candidates on unrounded continuous `base_col`.
      2) Re-rank only those `band_k` candidates lexicographically by `tie_order`
         descending (with alphabetical `symbol` ascending as final tie-breaker).
      3) Return the resulting top `top_n` tickers.

    Setting `band_k <= top_n` recovers unbanded continuous ranking.
    """
    tie_list = list(tie_order)

    def _rank(month_df: pd.DataFrame, top_n: int = 15) -> List[str]:
        k = max(int(band_k), int(top_n))
        cols = ["symbol", base_col] + tie_list
        w = month_df[cols].dropna(subset=[base_col]).copy()
        w = w.sort_values(by=[base_col, "symbol"], ascending=[False, True], kind="mergesort")
        band = w.iloc[:k]
        if k > top_n and tie_list:
            sort_cols = tie_list + ["symbol"]
            ascending = [False] * len(tie_list) + [True]
            band = band.sort_values(by=sort_cols, ascending=ascending, kind="mergesort")
        return band["symbol"].astype(str).iloc[:top_n].tolist()

    return _rank


def int4d_qsg(month_df: pd.DataFrame, top_n: int = 15) -> List[str]:
    """Headline integer 4D model with pure four-pillar Quality-Strength-Growth tie-breaking."""
    return _INT4D_QSG(month_df, top_n)


def int4d_qisg(month_df: pd.DataFrame, top_n: int = 15) -> List[str]:
    """Production-variant integer 4D model with Quality-Income-Strength-Growth tie-breaking."""
    return _INT4D_QISG(month_df, top_n)


def int4d_alpha(month_df: pd.DataFrame, top_n: int = 15) -> List[str]:
    """Integer 4D control with pure alphabetical tie-breaking."""
    return _INT4D_ALPHA(month_df, top_n)


def cont4d(month_df: pd.DataFrame, top_n: int = 15) -> List[str]:
    """Unrounded, unbanded continuous 4D composite baseline."""
    return _CONT4D(month_df, top_n)


def cont4d_band22_qsg(month_df: pd.DataFrame, top_n: int = 15) -> List[str]:
    """Continuous 4D with explicit Top-22 candidate band re-ranked by Q -> S -> G."""
    return _CONT4D_B22_QSG(month_df, top_n)


def cont4d_band22_qisg(month_df: pd.DataFrame, top_n: int = 15) -> List[str]:
    """Continuous 4D with explicit Top-22 candidate band re-ranked by Q -> I -> S -> G."""
    return _CONT4D_B22_QISG(month_df, top_n)


def score_5d(month_df: pd.DataFrame, top_n: int = 15) -> List[str]:
    """Equal 5-pillar model assigning 20% weight to dividend Income (`I`) with Q -> I -> S -> G tie-break."""
    w = month_df.copy()
    w["int_5d"] = compute_5d_score(w)
    sort_cols = ["int_5d", "Q", "I", "S", "G", "symbol"]
    ascending = [False, False, False, False, False, True]
    w = w.sort_values(by=sort_cols, ascending=ascending, kind="mergesort")
    return w["symbol"].astype(str).iloc[:top_n].tolist()


def generate_all_24_permutations() -> Dict[str, RankerFn]:
    """
    Generate all 24 (4!) lexicographic tie-break permutations of `Int_4D`
    over `{V, G, Q, S}`, keyed e.g. as `'Q->S->G->V'`.
    """
    perms: Dict[str, RankerFn] = {}
    for order in itertools.permutations(("Q", "S", "G", "V")):
        label = "->".join(order)
        perms[label] = make_lexicographic_int_ranker(tie_order=order, score_col="int_4d")
    return perms


_INT4D_QSG = make_lexicographic_int_ranker(("Q", "S", "G"))
_INT4D_QISG = make_lexicographic_int_ranker(("Q", "I", "S", "G"))
_INT4D_ALPHA = make_lexicographic_int_ranker(())
_CONT4D = make_cont_band_ranker(band_k=0, tie_order=(), base_col="cont_4d")
_CONT4D_B22_QSG = make_cont_band_ranker(band_k=22, tie_order=("Q", "S", "G"), base_col="cont_4d")
_CONT4D_B22_QISG = make_cont_band_ranker(band_k=22, tie_order=("Q", "I", "S", "G"), base_col="cont_4d")

RANKERS: Dict[str, RankerFn] = {
    "int4d_qsg": int4d_qsg,
    "int4d_qisg": int4d_qisg,
    "int4d_alpha": int4d_alpha,
    "cont4d": cont4d,
    "cont4d_band22_qsg": cont4d_band22_qsg,
    "cont4d_band22_qisg": cont4d_band22_qisg,
    "5d": score_5d,
}


def register_ranker(name: str, fn: RankerFn, overwrite: bool = True) -> None:
    """Register a user-defined `RankerFn` plugin under `name`."""
    if not overwrite and name in RANKERS:
        raise ValueError(f"Ranker '{name}' is already registered.")
    RANKERS[name] = fn


def get_ranker(name: str) -> RankerFn:
    """Look up a registered built-in or plugin ranker by name."""
    if name in RANKERS:
        return RANKERS[name]
    if "->" in name:
        parts = tuple(p.strip().upper() for p in name.split("->") if p.strip())
        if len(parts) == 4 and set(parts) == set(PILLAR_COLS):
            return make_lexicographic_int_ranker(tie_order=parts)
    raise KeyError(
        f"Unknown ranker '{name}'. Available built-ins: {sorted(RANKERS.keys())} "
        "or any 4-pillar permutation string such as 'Q->G->S->V'."
    )


def compute_tie_group_stats(scores_df: pd.DataFrame, top_n: int = 15) -> dict:
    """
    Audit integer tie prevalence at the `top_n` selection boundary on `int_4d`.
    """
    tie_months = 0
    tie_sizes: List[int] = []
    contested_slots: List[int] = []
    thresholds: List[int] = []
    total_months = 0

    for _, grp in scores_df.groupby("rebalance_date", sort=True):
        vals = np.sort(grp["int_4d"].dropna().to_numpy(dtype=int))[::-1]
        if len(vals) < top_n:
            continue
        total_months += 1
        s_cut = int(vals[top_n - 1])
        thresholds.append(s_cut)
        n_above = int(np.sum(vals > s_cut))
        n_tie = int(np.sum(vals == s_cut))
        if n_tie > 1:
            tie_months += 1
        tie_sizes.append(n_tie)
        contested_slots.append(top_n - n_above)

    return {
        "n_months": total_months,
        "tie_months": tie_months,
        "tie_month_pct": round(100.0 * tie_months / max(total_months, 1), 2),
        "mean_threshold_score": round(float(np.mean(thresholds)), 2),
        "median_threshold_score": round(float(np.median(thresholds)), 2),
        "mean_tie_group_size": round(float(np.mean(tie_sizes)), 2),
        "median_tie_group_size": round(float(np.median(tie_sizes)), 2),
        "iqr_tie_group_size": (
            round(float(np.percentile(tie_sizes, 25)), 2),
            round(float(np.percentile(tie_sizes, 75)), 2),
        ),
        "min_max_tie_group_size": (int(min(tie_sizes)), int(max(tie_sizes))),
        "mean_contested_slots": round(float(np.mean(contested_slots)), 2),
    }
