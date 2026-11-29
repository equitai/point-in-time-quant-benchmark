"""
Newey-West HAC (L = 6) multi-factor asset pricing regressions (CAPM through FF6)
and paired strategy return spread inference.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm

FACTOR_MODELS: Dict[str, List[str]] = {
    "CAPM": ["Mkt-RF"],
    "FF3": ["Mkt-RF", "SMB", "HML"],
    "Carhart4": ["Mkt-RF", "SMB", "HML", "MOM"],
    "FF5": ["Mkt-RF", "SMB", "HML", "RMW", "CMA"],
    "FF6": ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"],
}


def load_ff6_csv(path: str) -> pd.DataFrame:
    """
    Load monthly Fama-French + Momentum factors from a CSV file.

    Accepts either decimal returns (e.g., 0.012 = 1.2%) or percentage returns
    (e.g., 1.20 = 1.2%). If values exceed 0.50 in median/max magnitude typical of
    percent-unit tables (e.g., Kenneth French Data Library CSVs), values are
    automatically scaled by 0.01.
    """
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    date_col = next((c for c in df.columns if c.lower() in ("date", "month", "yyyymm", "period")), df.columns[0])
    dt_raw = df[date_col].astype(str).str.strip()
    if dt_raw.str.match(r"^\d{6}$").all():
        idx = pd.to_datetime(dt_raw, format="%Y%m").dt.to_period("M")
    else:
        idx = pd.to_datetime(dt_raw).dt.to_period("M")
    df.index = idx

    rename_map = {}
    for col in df.columns:
        cl = col.lower().replace("_", "").replace(" ", "")
        if cl in ("mktrf", "mkt-rf", "marketrf"):
            rename_map[col] = "Mkt-RF"
        elif cl == "smb":
            rename_map[col] = "SMB"
        elif cl == "hml":
            rename_map[col] = "HML"
        elif cl == "rmw":
            rename_map[col] = "RMW"
        elif cl == "cma":
            rename_map[col] = "CMA"
        elif cl in ("mom", "umd", "wml"):
            rename_map[col] = "MOM"
        elif cl == "rf":
            rename_map[col] = "RF"
    df = df.rename(columns=rename_map)

    factor_cols = [c for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM", "RF"] if c in df.columns]
    for c in factor_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[factor_cols].dropna(subset=[c for c in factor_cols if c != "RF"])

    # Auto-detect percentage-unit input (e.g., 1.5 instead of 0.015)
    if not df.empty and df["Mkt-RF"].abs().max() > 0.45:
        df[factor_cols] = df[factor_cols] / 100.0
    if "RF" not in df.columns:
        df["RF"] = 0.0
    return df.sort_index()


def _normalize_monthly_series(returns: pd.Series) -> pd.Series:
    s = returns.dropna().copy()
    if not isinstance(s.index, pd.PeriodIndex):
        s.index = pd.to_datetime(s.index).to_period("M")
    return s.astype(float)


def compute_factor_regression(
    monthly_returns: pd.Series,
    factors_df: pd.DataFrame,
    factor_cols: Sequence[str] = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"),
    maxlags: int = 6,
    is_excess_return: bool = False,
) -> Dict[str, object]:
    """
    Estimate Newey-West HAC OLS factor regression on monthly returns.

    Annualized alpha is computed both geometrically, ((1 + alpha_m)^12 - 1) * 100,
    and arithmetically, alpha_m * 12 * 100, with 95% normal-theory HAC confidence
    intervals carried through the same compounding transform.
    """
    rp = _normalize_monthly_series(monthly_returns)
    fdf = factors_df.copy()
    if not isinstance(fdf.index, pd.PeriodIndex):
        fdf.index = pd.to_datetime(fdf.index).to_period("M")

    req_cols = list(factor_cols) + ([] if (is_excess_return or "RF" not in fdf.columns) else ["RF"])
    joined = pd.merge(
        rp.to_frame("Port_Ret"),
        fdf[req_cols],
        left_index=True,
        right_index=True,
        how="inner",
    ).dropna()

    if len(joined) < len(factor_cols) + 4:
        raise ValueError(f"Insufficient aligned monthly observations ({len(joined)}) for regression.")

    y = joined["Port_Ret"] if (is_excess_return or "RF" not in joined.columns) else (joined["Port_Ret"] - joined["RF"])
    x = sm.add_constant(joined[list(factor_cols)])
    model = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": int(maxlags)})

    alpha_m = float(model.params["const"])
    alpha_se = float(model.bse["const"])
    alpha_t = float(model.tvalues["const"])
    alpha_p = float(model.pvalues["const"])

    alpha_ann_geom = ((1.0 + alpha_m) ** 12 - 1.0) * 100.0 if alpha_m > -1.0 else -100.0
    alpha_ann_arith = alpha_m * 12.0 * 100.0
    ci_low_m = alpha_m - 1.96 * alpha_se
    ci_high_m = alpha_m + 1.96 * alpha_se
    ci_low_geom = ((1.0 + ci_low_m) ** 12 - 1.0) * 100.0 if ci_low_m > -1.0 else -100.0
    ci_high_geom = ((1.0 + ci_high_m) ** 12 - 1.0) * 100.0

    betas: Dict[str, Dict[str, float]] = {}
    for col in factor_cols:
        betas[col] = {
            "beta": round(float(model.params[col]), 4),
            "t_stat": round(float(model.tvalues[col]), 2),
            "p_val": round(float(model.pvalues[col]), 4),
        }

    return {
        "n_months": int(len(joined)),
        "maxlags": int(maxlags),
        "alpha_monthly": alpha_m,
        "alpha_ann_geom_pct": round(alpha_ann_geom, 2),
        "alpha_ann_arith_pct": round(alpha_ann_arith, 2),
        "alpha_t_stat": round(alpha_t, 2),
        "alpha_p_val": round(alpha_p, 4),
        "alpha_ci95_geom_pct": (round(ci_low_geom, 2), round(ci_high_geom, 2)),
        "r2_adj": round(float(model.rsquared_adj), 3),
        "residual_vol_ann_pct": round(float(np.std(model.resid, ddof=len(factor_cols) + 1) * math.sqrt(12.0) * 100.0), 2),
        "betas": betas,
    }


def compute_ff6_hac(
    monthly_returns: pd.Series,
    factors_df: pd.DataFrame,
    maxlags: int = 6,
    is_excess_return: bool = False,
) -> Dict[str, object]:
    """Convenience wrapper for Fama-French 6-Factor (FF5 + MOM) HAC regression."""
    return compute_factor_regression(
        monthly_returns=monthly_returns,
        factors_df=factors_df,
        factor_cols=FACTOR_MODELS["FF6"],
        maxlags=maxlags,
        is_excess_return=is_excess_return,
    )


def paired_spread_hac(
    returns_a: pd.Series,
    returns_b: pd.Series,
    maxlags: int = 6,
) -> Dict[str, float]:
    """
    Test whether the paired return spread (returns_a - returns_b) has a zero
    intercept using Newey-West HAC standard errors.
    """
    sa = _normalize_monthly_series(returns_a)
    sb = _normalize_monthly_series(returns_b)
    df = pd.DataFrame({"a": sa, "b": sb}).dropna()
    if len(df) < 6:
        raise ValueError(f"Insufficient paired months ({len(df)}).")
    diff = (df["a"] - df["b"]).to_numpy(dtype=float)
    res = sm.OLS(diff, np.ones((len(diff), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": int(maxlags)})
    mean_m = float(res.params[0])
    comp_a = float(np.prod(1.0 + df["a"].to_numpy()) ** (12.0 / len(df)) - 1.0)
    comp_b = float(np.prod(1.0 + df["b"].to_numpy()) ** (12.0 / len(df)) - 1.0)
    return {
        "n_months": int(len(df)),
        "ann_spread_arith_pct": round(mean_m * 12.0 * 100.0, 2),
        "ann_cagr_diff_pct": round((comp_a - comp_b) * 100.0, 2),
        "t_stat": round(float(res.tvalues[0]), 2),
        "p_val": round(float(res.pvalues[0]), 4),
    }
