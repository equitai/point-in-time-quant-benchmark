"""
Bailey & Lopez de Prado (2014) Probabilistic Sharpe Ratio (PSR), Deflated Sharpe
Ratio (DSR), and Stress DSR calculators.

Reference:
    Bailey, D. H., & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio:
    Correcting for Selection Bias, Backtest Overfitting, and Non-Normality.
    Journal of Portfolio Management, 40(5), 94-107.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER_MASCHERONI = 0.5772156649015329


def return_moments(returns: Sequence[float]) -> Dict[str, float]:
    """
    Compute non-annualized and annualized sample Sharpe ratio plus sample skewness
    and Pearson (non-excess) kurtosis for a return series.
    """
    arr = np.asarray(returns, dtype=float)
    arr = arr[~np.isnan(arr)]
    t_obs = len(arr)
    if t_obs < 3:
        raise ValueError(f"Need at least 3 observations, got {t_obs}.")
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    sr = mu / sd if sd > 0 else 0.0
    g3 = float(skew(arr, bias=False))
    # fisher=False -> Pearson kurtosis (Normal = 3.0), matching Bailey & Lopez de Prado (2014) Eq. (2)
    g4 = float(kurtosis(arr, fisher=False, bias=False))
    return {
        "n_obs": t_obs,
        "mean": mu,
        "std": sd,
        "sr_period": sr,
        "sr_ann_12": sr * math.sqrt(12.0),
        "skew": g3,
        "kurt_pearson": g4,
    }


def compute_psr(
    sr: float,
    sr_benchmark: float,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis_pearson: float = 3.0,
) -> Dict[str, float]:
    """
    Compute the Probabilistic Sharpe Ratio P(SR* > sr_benchmark) in non-annualized
    per-period Sharpe units (Bailey & Lopez de Prado, 2014, Eq. 2).
    """
    if n_obs <= 1:
        raise ValueError("n_obs must be > 1.")
    var_term = (
        1.0
        - float(skewness) * float(sr)
        + ((float(kurtosis_pearson) - 1.0) / 4.0) * (float(sr) ** 2)
    )
    if var_term <= 0.0:
        var_term = 1e-12
    se = math.sqrt(var_term / float(n_obs - 1))
    z_stat = (float(sr) - float(sr_benchmark)) / se
    prob = float(norm.cdf(z_stat))
    return {"psr": prob, "z_stat": z_stat, "sr_benchmark": float(sr_benchmark)}


def expected_max_sharpe(n_trials: int, sigma_trials: float) -> float:
    """
    Approximate the expected maximum Sharpe ratio across `n_trials` independent
    trials with cross-trial Sharpe standard deviation `sigma_trials`
    (Bailey & Lopez de Prado, 2014, Eq. 8).
    """
    if n_trials <= 1 or sigma_trials <= 0.0:
        return 0.0
    z1 = float(norm.ppf(1.0 - 1.0 / float(n_trials)))
    z2 = float(norm.ppf(1.0 - 1.0 / (float(n_trials) * math.e)))
    return float(sigma_trials) * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)


def compute_dsr(
    sr: float,
    n_obs: int,
    skewness: float,
    kurtosis_pearson: float,
    n_trials: int,
    sigma_trials: float,
    stress_sigma_trials: Optional[float] = 0.05,
) -> Dict[str, float]:
    """
    Compute Deflated Sharpe Ratio (DSR) and conservative uncorrelated Stress DSR.

    All Sharpe inputs (`sr`, `sigma_trials`, `stress_sigma_trials`) are expressed in
    per-period (e.g., monthly) non-annualized units.
    """
    sr0 = expected_max_sharpe(n_trials=n_trials, sigma_trials=sigma_trials)
    res = compute_psr(
        sr=sr,
        sr_benchmark=sr0,
        n_obs=n_obs,
        skewness=skewness,
        kurtosis_pearson=kurtosis_pearson,
    )
    out = {
        "dsr": res["psr"],
        "dsr_z": res["z_stat"],
        "sr0_period": sr0,
        "sr0_ann_12": sr0 * math.sqrt(12.0),
        "n_trials": int(n_trials),
        "sigma_trials": float(sigma_trials),
    }
    if stress_sigma_trials is not None:
        sr0_stress = expected_max_sharpe(n_trials=n_trials, sigma_trials=stress_sigma_trials)
        res_stress = compute_psr(
            sr=sr,
            sr_benchmark=sr0_stress,
            n_obs=n_obs,
            skewness=skewness,
            kurtosis_pearson=kurtosis_pearson,
        )
        out["stress_dsr"] = res_stress["psr"]
        out["stress_dsr_z"] = res_stress["z_stat"]
        out["stress_sigma_trials"] = float(stress_sigma_trials)
    return out
