#!/usr/bin/env python3
"""
Point-in-Time Quantitative Equity Evaluation Benchmark Runner.

Two operating modes:
  1. Default Offline Score Audit (`python run_benchmark.py`):
     Runs directly on `data/sample_2018_2023_scores.csv.gz` with zero external price data,
     auditing Top-15 selection overlap, integer tie-group statistics, 24-permutation diversity,
     the custom plugin ranker template, and running deterministic unit/self-checks on
     `PortfolioSimulator`, `ff6_hac`, `dsr`, and `mc_delisting`.
  2. Bring-Your-Own-Prices (`python run_benchmark.py --prices prices.csv [...]`):
     Executes full daily mark-to-market simulation on user-supplied `(date, symbol, open,
     adj_close)` prices and optional Fama-French 6-factor data (`--ff6 ff6.csv`).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.custom_ranker_template import custom_weighted_ranker
from src.dsr import compute_dsr, compute_psr, return_moments
from src.ff6_hac import compute_ff6_hac, load_ff6_csv, paired_spread_hac
from src.mc_delisting import run_mc_delisting_stress
from src.ranking import (
    RANKERS,
    compute_tie_group_stats,
    generate_all_24_permutations,
    get_ranker,
    register_ranker,
)
from src.simulator import PortfolioSimulator

DEFAULT_SCORES_PATH = os.path.join(REPO_ROOT, "data", "sample_2018_2023_scores.csv.gz")


def _implied_turnover_pct(picks_seq: List[List[str]], top_n: int) -> float:
    """Compute average monthly one-way slot turnover across consecutive Top-N rosters."""
    if len(picks_seq) < 2:
        return 0.0
    tovs = []
    prev = set(picks_seq[0])
    for cur_list in picks_seq[1:]:
        cur = set(cur_list)
        replaced = len(cur - prev)
        tovs.append(100.0 * replaced / float(top_n))
        prev = cur
    return float(np.mean(tovs))


def _run_module_self_checks() -> None:
    """Verify simulator, FF6 HAC, DSR, and MC delisting engines offline on synthetic data."""
    print("\n[Offline Engine Self-Checks (Deterministic Synthetic Verification)]")

    # 1. Bailey & Lopez de Prado (2014) canonical parity check vs Working Paper Table 5
    psr_res = compute_psr(sr=1.175 / math.sqrt(12.0), sr_benchmark=0.0, n_obs=151, skewness=0.037, kurtosis_pearson=3.475)
    dsr_178 = compute_dsr(
        sr=1.175 / math.sqrt(12.0),
        n_obs=151,
        skewness=0.037,
        kurtosis_pearson=3.475,
        n_trials=178,
        sigma_trials=0.0159,
        stress_sigma_trials=0.05,
    )
    assert abs(psr_res["psr"] * 100.0 - 100.0) < 0.02
    assert abs(dsr_178["dsr"] * 100.0 - 99.98) < 0.02
    assert abs(dsr_178["stress_dsr"] * 100.0 - 99.21) < 0.02
    print(
        f"  dsr.py parity check: PSR={psr_res['psr']*100:.2f}%, "
        f"DSR(M=178)={dsr_178['dsr']*100:.2f}% (z={dsr_178['dsr_z']:.2f}), "
        f"Stress DSR={dsr_178['stress_dsr']*100:.2f}% -> OK"
    )

    # 2. PortfolioSimulator check on synthetic daily open/adj_close prices (LWR vs Strict EW)
    bdays = pd.bdate_range("2020-01-02", "2020-07-31")
    tickers = [f"SYM{i:02d}" for i in range(1, 21)]
    rng = np.random.default_rng(7)
    price_rows = []
    score_rows = []
    reb_months = pd.date_range("2020-01-01", "2020-07-01", freq="MS")
    for sym_i, sym in enumerate(tickers):
        daily_mu = 0.0008 if sym_i == 0 else 0.0003
        rets = daily_mu + rng.normal(0.0, 0.012, size=len(bdays))
        closes = 100.0 * np.cumprod(1.0 + rets)
        opens = np.concatenate(([100.0], closes[:-1] * (1.0 + rng.normal(0.0, 0.001, size=len(bdays) - 1))))
        for d, o, c in zip(bdays, opens, closes):
            price_rows.append((d.strftime("%Y-%m-%d"), sym, float(o), float(c)))
    for mdt in reb_months:
        ds = mdt.strftime("%Y-%m-%d")
        for sym_i, sym in enumerate(tickers):
            val = 9 if sym_i < 10 else 6
            score_rows.append((ds, sym, val, 8, 9, 8, 5, int(np.floor((val + 25) / 4.0 * 10 + 0.5)), float((val + 25) / 4.0 * 10)))

    syn_prices = pd.DataFrame(price_rows, columns=["date", "symbol", "open", "adj_close"])
    syn_scores = pd.DataFrame(score_rows, columns=["rebalance_date", "symbol", "V", "G", "Q", "S", "I", "int_4d", "cont_4d"])

    sim = PortfolioSimulator(syn_prices)
    res_lwr = sim.run(syn_scores, get_ranker("int4d_qsg"), top_n=15, rebalance_mode="let_winners_ride", slippage_bps=0.0)
    res_sew = sim.run(syn_scores, get_ranker("int4d_qsg"), top_n=15, rebalance_mode="strict_ew", slippage_bps=20.0)
    assert res_lwr.metrics["n_months"] >= 6
    assert abs(res_sew.concentration["mean_hhi"] - (1.0 / 15.0)) < 0.005
    print(
        f"  simulator.py check: LWR ROI={res_lwr.metrics['roi_pct']:+.2f}% | "
        f"Strict EW Net ROI={res_sew.metrics['roi_pct']:+.2f}% "
        f"(Eff.N={res_sew.concentration['mean_effective_n']:.2f}) -> OK"
    )

    # 3. FF6 HAC regression + paired spread test on synthetic 36-month series
    idx_m = pd.period_range("2020-01", periods=36, freq="M")
    mkt = rng.normal(0.008, 0.04, size=36)
    factors = pd.DataFrame(
        {
            "Mkt-RF": mkt,
            "SMB": rng.normal(0.001, 0.025, size=36),
            "HML": rng.normal(0.000, 0.025, size=36),
            "RMW": rng.normal(0.002, 0.020, size=36),
            "CMA": rng.normal(0.001, 0.020, size=36),
            "MOM": rng.normal(0.002, 0.030, size=36),
            "RF": np.full(36, 0.0015),
        },
        index=idx_m,
    )
    port_a = pd.Series(0.006 + factors["RF"].to_numpy() + 1.0 * mkt + rng.normal(0.0, 0.015, size=36), index=idx_m)
    port_b = pd.Series(0.002 + factors["RF"].to_numpy() + 1.0 * mkt + rng.normal(0.0, 0.015, size=36), index=idx_m)
    ff6_res = compute_ff6_hac(port_a, factors, maxlags=6)
    paired_res = paired_spread_hac(port_a, port_b, maxlags=6)
    mom_res = return_moments(port_a - factors["RF"])
    assert ff6_res["n_months"] == 36 and paired_res["n_months"] == 36 and mom_res["n_obs"] == 36
    print(
        f"  ff6_hac.py check: synthetic FF6 alpha={ff6_res['alpha_ann_geom_pct']:+.2f}% "
        f"(t={ff6_res['alpha_t_stat']:.2f}), paired spread={paired_res['ann_spread_arith_pct']:+.2f}%/yr -> OK"
    )

    # 4. Monte Carlo delisting stress test check (1,000 seeds)
    const_rets = pd.DataFrame(
        0.015 + rng.normal(0.0, 0.05, size=(36, 15)),
        index=idx_m,
        columns=[f"slot_{i+1}" for i in range(15)],
    )
    mc_res = run_mc_delisting_stress(const_rets, k_per_year=1, shock_return=-0.80, n_seeds=1000, factors_df=factors)
    assert mc_res["total_shocks"] == 3 and mc_res["n_seeds"] == 1000
    print(
        f"  mc_delisting.py check (1,000 seeds, k=1/yr at -80%): "
        f"Med CAGR={mc_res['cagr_median_pct']:+.2f}% | Med FF6 alpha={mc_res['ff6_alpha_median_pct']:+.2f}% -> OK"
    )


def run_offline_audit(scores_df: pd.DataFrame, top_n: int = 15) -> None:
    """Default zero-external-data mode auditing 2018-2023 scores and plugin execution."""
    print("==========================================================================")
    print(" Point-in-Time Quant Benchmark — Offline Score Audit (Zero Price Data)")
    print("==========================================================================")
    dates = sorted(scores_df["rebalance_date"].unique().tolist())
    print(
        f"Dataset: {len(scores_df):,} rows | {len(dates)} monthly rebalances "
        f"({dates[0]} .. {dates[-1]}) | {scores_df['symbol'].nunique():,} unique symbols | "
        f"NaNs={int(scores_df.isna().sum().sum())}"
    )

    delisted_present = []
    for sym in ("SIVB", "FRC", "SBNY", "BBBY"):
        n_s = int((scores_df["symbol"] == sym).sum())
        if n_s > 0:
            last_dt = scores_df.loc[scores_df["symbol"] == sym, "rebalance_date"].max()
            delisted_present.append(f"{sym}({n_s}m, last={last_dt})")
    print(f"Delisted constituent audit: {', '.join(delisted_present)}")

    tie_stats = compute_tie_group_stats(scores_df, top_n=top_n)
    print("\n[Boundary Tie-Group Statistics for Int_4D at Rank 15 (2018-2023)]")
    print(
        f"  Months with tie: {tie_stats['tie_months']}/{tie_stats['n_months']} "
        f"({tie_stats['tie_month_pct']:.1f}%) | Median S_15={tie_stats['median_threshold_score']:.1f} "
        f"(mean {tie_stats['mean_threshold_score']:.2f})"
    )
    print(
        f"  Tie-group size:  median={tie_stats['median_tie_group_size']:.1f}, "
        f"mean={tie_stats['mean_tie_group_size']:.2f}, IQR={tie_stats['iqr_tie_group_size']}, "
        f"range={tie_stats['min_max_tie_group_size']} | Mean contested slots={tie_stats['mean_contested_slots']:.2f}/{top_n}"
    )

    # Register custom weighted ranker plugin from examples
    plugin_fn = custom_weighted_ranker(
        pillar_weights={"V": 0.25, "G": 0.20, "Q": 0.30, "S": 0.25},
        band_k=22,
        tie_order=("Q", "S", "G"),
        quantize_step=0.5,
    )
    register_ranker("plugin_custom_q_b22", plugin_fn)

    models_to_audit = [
        ("int4d_qsg", "Headline Int_4D (Q->S->G)"),
        ("int4d_qisg", "Production Int_4D (Q->I->S->G)"),
        ("int4d_alpha", "Int_4D (Alphabetical)"),
        ("cont4d", "Unbanded Cont_Full_4D (K=15)"),
        ("cont4d_band22_qsg", "Cont_Full_4D + Band(K=22) Q->S->G"),
        ("cont4d_band22_qisg", "Cont_Full_4D + Band(K=22) Q->I->S->G"),
        ("5d", "5D (Equal Income 20%)"),
        ("plugin_custom_q_b22", "Plugin: custom_weighted_ranker (K=22)"),
    ]

    grouped = [(d, grp) for d, grp in scores_df.groupby("rebalance_date", sort=True)]
    rosters: Dict[str, List[List[str]]] = {}
    for key, _ in models_to_audit:
        fn = get_ranker(key)
        rosters[key] = [fn(grp, top_n) for _, grp in grouped]

    head_sets = [set(x) for x in rosters["int4d_qsg"]]
    print("\n[Top-15 Selection Overlap & Implied Monthly Selection Turnover (2018-2023)]")
    print(f"  {'Model':40s} | {'Overlap vs Headline':>19s} | {'Implied Turnover':>16s}")
    print("  " + "-" * 81)
    for key, label in models_to_audit:
        seq = rosters[key]
        ov = float(np.mean([len(set(seq[i]) & head_sets[i]) / float(top_n) * 100.0 for i in range(len(seq))]))
        tov = _implied_turnover_pct(seq, top_n=top_n)
        print(f"  {label:40s} | {ov:18.1f}% | {tov:15.1f}%")

    # 24-permutation tie-break diversity audit
    perms = generate_all_24_permutations()
    perm_ovs = []
    for p_fn in perms.values():
        p_seq = [set(p_fn(grp, top_n)) for _, grp in grouped]
        perm_ovs.append(float(np.mean([len(p_seq[i] & head_sets[i]) / float(top_n) * 100.0 for i in range(len(p_seq))])))
    print(
        f"\n  All 24 (4!) Int_4D permutations vs Headline Q->S->G overlap: "
        f"mean={np.mean(perm_ovs):.1f}%, range=[{np.min(perm_ovs):.1f}%, {np.max(perm_ovs):.1f}%]"
    )

    print(f"\n  Sample Headline Top-15 ({dates[0]}):  {rosters['int4d_qsg'][0]}")
    print(f"  Sample Headline Top-15 ({dates[-1]}): {rosters['int4d_qsg'][-1]}")

    _run_module_self_checks()
    print("\nOffline audit complete. To run full return/FF6 backtests, pass `--prices <csv>` (BYOP mode).")


def run_byop_mode(args: argparse.Namespace, scores_df: pd.DataFrame) -> None:
    """Execute full Bring-Your-Own-Prices simulation and factor/DSR/MC audit."""
    print("==========================================================================")
    print(" Point-in-Time Quant Benchmark — Bring-Your-Own-Prices (BYOP) Mode")
    print("==========================================================================")
    if "survivorship" in os.path.basename(args.prices).lower():
        print(
            "[WARNING] Filename suggests a survivorship-biased demo file. Treat results "
            "strictly as a pipeline smoke test, not point-in-time validation.\n"
        )

    prices_df = pd.read_csv(args.prices)
    factors_df = load_ff6_csv(args.ff6) if args.ff6 else None
    rf_daily: Optional[pd.Series] = None
    if factors_df is not None and "RF" in factors_df.columns:
        rf_m = factors_df["RF"]
        p_dates = pd.to_datetime(prices_df["date"].drop_duplicates().sort_values())
        rf_daily = pd.Series(
            [float(rf_m.get(d.to_period("M"), 0.0)) / 21.0 for d in p_dates],
            index=pd.DatetimeIndex(p_dates),
        )

    rank_fn = get_ranker(args.ranker)
    sim = PortfolioSimulator(prices_df, execution_price=args.exec_price)
    res = sim.run(
        scores_df=scores_df,
        rank_fn=rank_fn,
        top_n=args.top_n,
        rebalance_mode=args.rebalance,
        slippage_bps=args.slippage_bps,
        rf_daily=rf_daily,
    )

    m = res.metrics
    c = res.concentration
    print(
        f"Configuration: ranker={args.ranker} | rebalance={args.rebalance} | "
        f"top_n={args.top_n} | slippage={args.slippage_bps:.1f} bps one-way "
        f"({2.0 * args.slippage_bps:.1f} bps RT)"
    )
    print(f"Window: {res.equity_curve.index[0].strftime('%Y-%m-%d')} .. {res.equity_curve.index[-1].strftime('%Y-%m-%d')} ({m['n_trading_days']} days, {m['n_months']} months)")
    print(f"  Cumulative ROI:       {m['roi_pct']:+.2f}%")
    print(f"  CAGR:                 {m['cagr_pct']:.2f}%")
    print(f"  Annualized Vol:       {m['ann_vol_pct']:.2f}%")
    print(f"  Raw Daily Sharpe:     {m['raw_daily_sharpe']:.3f}")
    if m["exc_rf_daily_sharpe"] is not None:
        print(f"  Excess-RF Daily SR:   {m['exc_rf_daily_sharpe']:.3f}")
    print(f"  Max Drawdown:         {m['max_dd_pct']:.2f}% (Calmar={m['calmar']:.3f})")
    print(f"  Monthly Turnover:     {m['avg_monthly_turnover_pct']:.2f}% | Trades={m['total_trades']} (Win={m['win_rate_pct']:.1f}%, Hold={m['avg_hold_days']:.1f}d)")
    if c:
        print(
            f"  Concentration:        Peak={c['max_single_weight_pct']:.2f}% ({c['max_single_symbol']} on {c['max_single_date']}) | "
            f"Mean HHI={c['mean_hhi']:.4f} (Eff.N={c['mean_effective_n']:.1f})"
        )

    if factors_df is not None:
        ff6 = compute_ff6_hac(res.monthly_returns, factors_df, maxlags=6)
        exc_m = res.monthly_returns - factors_df["RF"].reindex(res.monthly_returns.index).fillna(0.0)
        mom = return_moments(exc_m)
        dsr_res = compute_dsr(
            sr=mom["sr_period"],
            n_obs=mom["n_obs"],
            skewness=mom["skew"],
            kurtosis_pearson=mom["kurt_pearson"],
            n_trials=178,
            sigma_trials=0.0159,
            stress_sigma_trials=0.05,
        )
        print(
            f"\n[Newey-West HAC (L=6) FF6 & DSR]\n"
            f"  FF6 Alpha (geom):     {ff6['alpha_ann_geom_pct']:+.2f}%/yr (t={ff6['alpha_t_stat']:.2f}, p={ff6['alpha_p_val']:.4f}, Adj.R2={ff6['r2_adj']:.3f})\n"
            f"  Monthly Exc Sharpe:   {mom['sr_ann_12']:.3f} (skew={mom['skew']:+.3f}, kurt={mom['kurt_pearson']:.3f})\n"
            f"  DSR (M=178, s=0.0159): {dsr_res['dsr']*100:.2f}% (z={dsr_res['dsr_z']:.2f}) | Stress DSR (s=0.05): {dsr_res['stress_dsr']*100:.2f}%"
        )

    if args.mc_seeds > 0 and not res.constituent_monthly_returns.empty:
        mc = run_mc_delisting_stress(
            res.constituent_monthly_returns,
            k_per_year=1,
            shock_return=args.mc_shock,
            n_seeds=args.mc_seeds,
            factors_df=factors_df,
        )
        ff6_mc_str = f", Med FF6 alpha={mc['ff6_alpha_median_pct']:+.2f}%" if "ff6_alpha_median_pct" in mc else ""
        print(
            f"\n[Monte Carlo Delisting Stress ({args.mc_seeds} seeds, k=1/yr at {args.mc_shock*100:.0f}%)]\n"
            f"  Median CAGR={mc['cagr_median_pct']:+.2f}% (5th pct={mc['cagr_p05_pct']:+.2f}%), "
            f"MaxDD={mc['max_dd_median_pct']:.2f}%{ff6_mc_str}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Point-in-Time Quantitative Equity Evaluation Benchmark")
    parser.add_argument("--scores", default=DEFAULT_SCORES_PATH, help="Path to monthly pre-computed scores CSV/CSV.gz.")
    parser.add_argument("--prices", default=None, help="Optional external prices CSV (`date,symbol,open,adj_close`).")
    parser.add_argument("--ff6", default=None, help="Optional Fama-French 6-Factor monthly CSV.")
    parser.add_argument("--ranker", default="int4d_qsg", help=f"Ranker name or permutation (built-ins: {sorted(RANKERS.keys())}).")
    parser.add_argument("--rebalance", default="let_winners_ride", choices=["let_winners_ride", "strict_ew"])
    parser.add_argument("--exec-price", default="open", choices=["open", "adj_close"])
    parser.add_argument("--top-n", type=int, default=15)
    parser.add_argument("--slippage-bps", type=float, default=20.0, help="One-way slippage in bps (20 = 40 bps round-trip).")
    parser.add_argument("--mc-seeds", type=int, default=200, help="Monte Carlo delisting stress seeds in BYOP mode (0 to skip).")
    parser.add_argument("--mc-shock", type=float, default=-0.80, help="Delisting monthly shock return in BYOP stress test.")
    args = parser.parse_args()

    scores_df = pd.read_csv(args.scores)
    if args.prices is None:
        run_offline_audit(scores_df, top_n=args.top_n)
    else:
        run_byop_mode(args, scores_df)


if __name__ == "__main__":
    main()
