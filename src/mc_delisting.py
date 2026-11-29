"""
1,000-seed Monte Carlo synthetic delisting & bankruptcy survivorship stress tester.

Implements the stress protocol in Section 5.3 of the paper:
In every calendar year, `k_per_year` randomly selected held positions have their
realized monthly return overwritten with a severe distress shock (e.g., -50% or -80%).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .ff6_hac import FACTOR_MODELS


def _fast_ff6_hac_alpha_t(
    y_excess: np.ndarray,
    x_mat: np.ndarray,
    xtx_inv: np.ndarray,
    proj: np.ndarray,
    maxlags: int = 6,
) -> tuple[float, float]:
    """
    Exact vectorized Newey-West HAC OLS matching `statsmodels.OLS.fit(cov_type='HAC')`
    to machine precision (~1e-12), avoiding per-seed DataFrame overhead across 1,000 runs.
    """
    beta = proj @ y_excess
    resid = y_excess - (x_mat @ beta)
    g = x_mat * resid[:, None]
    s_mat = g.T @ g
    denom = float(maxlags + 1)
    for lag in range(1, maxlags + 1):
        w = 1.0 - float(lag) / denom
        gamma = g[lag:].T @ g[:-lag]
        s_mat = s_mat + w * (gamma + gamma.T)
    cov = xtx_inv @ s_mat @ xtx_inv
    se0 = math.sqrt(max(float(cov[0, 0]), 1e-18))
    alpha_m = float(beta[0])
    alpha_ann = ((1.0 + alpha_m) ** 12 - 1.0) * 100.0 if alpha_m > -1.0 else -100.0
    return round(alpha_ann, 2), round(alpha_m / se0, 2)


def run_mc_delisting_stress(
    constituent_returns: pd.DataFrame,
    k_per_year: int = 1,
    shock_return: float = -0.80,
    n_seeds: int = 1000,
    base_seed: int = 42,
    factors_df: Optional[pd.DataFrame] = None,
    rf_monthly: Optional[pd.Series] = None,
    factor_cols: Sequence[str] = tuple(FACTOR_MODELS["FF6"]),
    maxlags: int = 6,
) -> Dict[str, object]:
    """
    Inject synthetic delisting/bankruptcy shocks across `constituent_returns`.

    Parameters
    ----------
    constituent_returns:
        DataFrame indexed by monthly dates or Period('M'), shape (n_months, n_holdings),
        containing decimal returns (e.g., 0.04 for +4%) for each active slot in each
        month. NaNs in unused slots are preserved and excluded from row averages.
    k_per_year:
        Number of held stock-month slots overwritten with `shock_return` in each
        unique calendar year.
    shock_return:
        Decimal monthly return assigned to shocked slots (e.g., -0.50 or -0.80).
    n_seeds:
        Number of Monte Carlo draws (default 1,000).
    base_seed:
        Deterministic RNG seed for reproducibility.
    factors_df:
        Optional Fama-French 6-Factor DataFrame; when supplied, computes median and
        5th-percentile Newey-West HAC6 FF6 alpha and t-statistic across seeds.
    rf_monthly:
        Optional monthly risk-free rate series for excess-return Sharpe calculation.
    """
    if constituent_returns.empty:
        raise ValueError("constituent_returns must not be empty.")

    ret_mat = constituent_returns.to_numpy(dtype=float)
    n_months, n_slots = ret_mat.shape
    idx = constituent_returns.index
    periods = idx if isinstance(idx, pd.PeriodIndex) else pd.to_datetime(idx).to_period("M")
    years = np.array([p.year for p in periods], dtype=int)
    unique_years = sorted(np.unique(years).tolist())

    valid_coords_by_year = {}
    for yr in unique_years:
        m_idxs = np.where(years == yr)[0]
        coords = [(int(m), int(j)) for m in m_idxs for j in range(n_slots) if not math.isnan(ret_mat[m, j])]
        valid_coords_by_year[yr] = coords

    if rf_monthly is not None:
        rf_s = rf_monthly.copy()
        if not isinstance(rf_s.index, pd.PeriodIndex):
            rf_s.index = pd.to_datetime(rf_s.index).to_period("M")
        rf_vec = rf_s.reindex(periods).fillna(0.0).to_numpy(dtype=float)
    elif factors_df is not None and "RF" in factors_df.columns:
        fdf_tmp = factors_df.copy()
        if not isinstance(fdf_tmp.index, pd.PeriodIndex):
            fdf_tmp.index = pd.to_datetime(fdf_tmp.index).to_period("M")
        rf_vec = fdf_tmp["RF"].reindex(periods).fillna(0.0).to_numpy(dtype=float)
    else:
        rf_vec = np.zeros(n_months, dtype=float)

    # Precompute aligned factor design matrix once before Monte Carlo loop
    use_ff6 = False
    align_mask = np.zeros(n_months, dtype=bool)
    x_mat = np.empty((0, 0), dtype=float)
    xtx_inv = np.empty((0, 0), dtype=float)
    proj = np.empty((0, 0), dtype=float)
    rf_aligned = np.empty(0, dtype=float)
    if factors_df is not None:
        fdf = factors_df.copy()
        if not isinstance(fdf.index, pd.PeriodIndex):
            fdf.index = pd.to_datetime(fdf.index).to_period("M")
        req_cols = list(factor_cols) + (["RF"] if "RF" in fdf.columns else [])
        aligned_f = fdf[req_cols].reindex(periods)
        valid_f = ~aligned_f[list(factor_cols)].isna().any(axis=1)
        if int(valid_f.sum()) >= len(factor_cols) + 4:
            use_ff6 = True
            align_mask = valid_f.to_numpy(dtype=bool)
            x_mat = np.column_stack(
                [np.ones(int(valid_f.sum()), dtype=float), aligned_f.loc[valid_f, list(factor_cols)].to_numpy(dtype=float)]
            )
            xtx_inv = np.linalg.inv(x_mat.T @ x_mat)
            proj = xtx_inv @ x_mat.T
            rf_aligned = (
                aligned_f.loc[valid_f, "RF"].fillna(0.0).to_numpy(dtype=float)
                if "RF" in aligned_f.columns
                else np.zeros(int(valid_f.sum()), dtype=float)
            )

    valid_mask = ~np.isnan(ret_mat)
    row_counts = np.maximum(valid_mask.sum(axis=1), 1)
    rng = np.random.default_rng(base_seed)

    cagrs = np.empty(n_seeds, dtype=float)
    sharpes = np.empty(n_seeds, dtype=float)
    max_dds = np.empty(n_seeds, dtype=float)
    ff6_alphas = np.empty(n_seeds, dtype=float) if use_ff6 else None
    ff6_tstats = np.empty(n_seeds, dtype=float) if use_ff6 else None

    yrs_span = float(n_months) / 12.0
    total_shocks_applied = 0

    loops = 1 if k_per_year <= 0 else n_seeds
    for s_idx in range(loops):
        work = ret_mat.copy()
        shocks_this_seed = 0
        if k_per_year > 0:
            for yr in unique_years:
                coords = valid_coords_by_year[yr]
                if not coords:
                    continue
                n_pick = min(int(k_per_year), len(coords))
                chosen = rng.choice(len(coords), size=n_pick, replace=False)
                for c_i in chosen:
                    m_i, j_i = coords[int(c_i)]
                    work[m_i, j_i] = float(shock_return)
                    shocks_this_seed += 1
        if s_idx == 0:
            total_shocks_applied = shocks_this_seed

        m_ret = np.where(valid_mask, work, 0.0).sum(axis=1) / row_counts
        wealth = np.cumprod(1.0 + m_ret)
        cagr = (float(wealth[-1]) ** (1.0 / yrs_span) - 1.0) * 100.0 if wealth[-1] > 0 else -100.0
        peak = np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:]
        mdd = float(np.min((wealth / peak) - 1.0) * 100.0)
        exc = m_ret - rf_vec
        sd = float(np.std(exc, ddof=1))
        sr_ann = (float(np.mean(exc)) / sd) * math.sqrt(12.0) if sd > 0 else 0.0

        cagrs[s_idx] = cagr
        sharpes[s_idx] = sr_ann
        max_dds[s_idx] = mdd

        if use_ff6 and ff6_alphas is not None and ff6_tstats is not None:
            a_pct, t_val = _fast_ff6_hac_alpha_t(m_ret[align_mask] - rf_aligned, x_mat, xtx_inv, proj, maxlags=maxlags)
            ff6_alphas[s_idx] = a_pct
            ff6_tstats[s_idx] = t_val

    if k_per_year <= 0:
        cagrs[:] = cagrs[0]
        sharpes[:] = sharpes[0]
        max_dds[:] = max_dds[0]
        if ff6_alphas is not None and ff6_tstats is not None:
            ff6_alphas[:] = ff6_alphas[0]
            ff6_tstats[:] = ff6_tstats[0]

    res: Dict[str, object] = {
        "k_per_year": int(k_per_year),
        "total_shocks": int(total_shocks_applied),
        "shock_return": float(shock_return),
        "n_seeds": int(n_seeds),
        "n_years": int(len(unique_years)),
        "cagr_median_pct": round(float(np.median(cagrs)), 2),
        "cagr_p05_pct": round(float(np.percentile(cagrs, 5)), 2),
        "sharpe_median": round(float(np.median(sharpes)), 3),
        "sharpe_p05": round(float(np.percentile(sharpes, 5)), 3),
        "max_dd_median_pct": round(float(np.median(max_dds)), 2),
        "max_dd_p05_pct": round(float(np.percentile(max_dds, 5)), 2),
    }
    if ff6_alphas is not None and ff6_tstats is not None:
        res["ff6_alpha_median_pct"] = round(float(np.median(ff6_alphas)), 2)
        res["ff6_alpha_p05_pct"] = round(float(np.percentile(ff6_alphas, 5)), 2)
        res["ff6_t_median"] = round(float(np.median(ff6_tstats)), 2)
        res["ff6_t_p05"] = round(float(np.percentile(ff6_tstats, 5)), 2)
    return res
