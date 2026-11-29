"""
Point-in-Time Portfolio Simulator (`Let Winners Ride` & `Strict Monthly Equal-Weight`).

Designed to execute any `rank_fn(month_df, top_n=15) -> list[str]` from
`src.ranking` against an external point-in-time price table `(date, symbol, open, adj_close)`.
Zero market data is bundled with this module (Bring-Your-Own-Prices architecture).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .ranking import RankerFn, validate_ranker_output

ALLOWED_REBALANCE_MODES = ("let_winners_ride", "strict_ew")


@dataclass
class SimulationResult:
    """Container for simulated portfolio curves, holdings ledger, and telemetry."""

    rebalance_mode: str
    slippage_bps: float
    top_n: int
    equity_curve: pd.Series
    daily_returns: pd.Series
    monthly_returns: pd.Series
    constituent_monthly_returns: pd.DataFrame
    holdings_history: pd.DataFrame
    metrics: Dict[str, object]
    concentration: Dict[str, object]


class PortfolioSimulator:
    """
    Monthly top-N equity backtest engine with symmetric one-way slippage and
    delisting liquidation at final observed prices.

    Parameters
    ----------
    prices_df:
        DataFrame with columns `date`, `symbol`, `open`, `adj_close` in consistent
        split/dividend-adjusted total-return units.
    execution_price:
        `'open'` (default; executes rebalance trades at rebalance-day opening price
        and marks day-end at `adj_close`) or `'adj_close'`.
    delist_grace_days:
        Calendar days after a symbol's final observed price before any residual holding
        is automatically liquidated at its final observed price (default `10`).
    """

    def __init__(
        self,
        prices_df: pd.DataFrame,
        execution_price: str = "open",
        delist_grace_days: int = 10,
    ) -> None:
        if execution_price not in ("open", "adj_close"):
            raise ValueError("execution_price must be 'open' or 'adj_close'.")
        self.execution_price = execution_price
        self.delist_grace_days = int(delist_grace_days)

        df = prices_df.copy()
        col_norm = {}
        for c in df.columns:
            cl = c.strip().lower()
            if cl in ("adjclose", "adj_close"):
                col_norm[c] = "adj_close"
            elif cl == "open":
                col_norm[c] = "open"
            elif cl == "date":
                col_norm[c] = "date"
            elif cl == "symbol":
                col_norm[c] = "symbol"
        df = df.rename(columns=col_norm)

        missing = [c for c in ("date", "symbol", "adj_close") if c not in df.columns]
        if missing:
            raise ValueError(f"prices_df missing required columns: {missing}")
        if "open" not in df.columns:
            df["open"] = df["adj_close"]

        df["date"] = pd.to_datetime(df["date"])
        df["symbol"] = df["symbol"].astype(str)
        df["adj_close"] = pd.to_numeric(df["adj_close"], errors="coerce")
        df["open"] = pd.to_numeric(df["open"], errors="coerce")
        df["open"] = df["open"].where(df["open"] > 0.0, df["adj_close"])
        df = df.dropna(subset=["date", "symbol", "adj_close"]).sort_values(["date", "symbol"], kind="mergesort")

        pivot_close = df.pivot_table(index="date", columns="symbol", values="adj_close", aggfunc="last")
        pivot_open = df.pivot_table(index="date", columns="symbol", values="open", aggfunc="last")
        pivot_open = pivot_open.reindex_like(pivot_close).fillna(pivot_close)

        self.dates = pd.DatetimeIndex(pivot_close.index)
        self.date_strs = [d.strftime("%Y-%m-%d") for d in self.dates]
        self.days_ordinal = np.array([d.toordinal() for d in self.dates], dtype=np.int64)
        self.n_days = len(self.dates)
        self.symbols = [str(s) for s in pivot_close.columns]
        self.sym_to_idx = {s: i for i, s in enumerate(self.symbols)}
        self.n_syms = len(self.symbols)

        self.C = pivot_close.to_numpy(dtype=np.float64)
        self.O = pivot_open.to_numpy(dtype=np.float64)

        # Last valid trading ordinal and final observed close per symbol (for delisting exits)
        self.max_ord = np.zeros(self.n_syms, dtype=np.int64)
        self.final_p = np.full(self.n_syms, np.nan, dtype=np.float64)
        for j in range(self.n_syms):
            valid_idx = np.flatnonzero(~np.isnan(self.C[:, j]))
            if len(valid_idx) > 0:
                last_k = int(valid_idx[-1])
                self.max_ord[j] = self.days_ordinal[last_k]
                self.final_p[j] = self.C[last_k, j]

    def _resolve_rebalance_schedule(
        self, scores_df: pd.DataFrame, rank_fn: RankerFn, top_n: int
    ) -> Tuple[Dict[int, Tuple[str, List[int]]], List[Tuple[str, int]]]:
        """
        Precompute ranked ticker indices for each rebalance_date and align each snapshot
        to the first available trading session >= rebalance_date.
        """
        required = {"rebalance_date", "symbol"}
        if not required.issubset(scores_df.columns):
            raise ValueError(f"scores_df must include {required}.")

        sdf = scores_df.copy()
        sdf["rebalance_date"] = pd.to_datetime(sdf["rebalance_date"]).dt.strftime("%Y-%m-%d")
        sdf["symbol"] = sdf["symbol"].astype(str)

        uni_by_reb_date: Dict[str, List[int]] = {}
        for rdate, grp in sdf.groupby("rebalance_date", sort=True):
            # Ask plugin for deeper bench (up to 3x top_n) as fallback if top names lack price on day t
            raw_picks = rank_fn(grp, max(top_n * 3, 45))
            ranked_syms = validate_ranker_output(raw_picks, grp, max(top_n * 3, 45))
            uni_by_reb_date[rdate] = [self.sym_to_idx[s] for s in ranked_syms if s in self.sym_to_idx]

        reb_events: Dict[int, Tuple[str, List[int]]] = {}
        reb_order: List[Tuple[str, int]] = []
        date_arr = np.array(self.date_strs)
        for rdate in sorted(uni_by_reb_date.keys()):
            pos = int(np.searchsorted(date_arr, rdate, side="left"))
            if pos < self.n_days:
                # Advance past prior assigned day if multiple snapshots fell on holidays before same day
                if pos in reb_events:
                    continue
                reb_events[pos] = (rdate, uni_by_reb_date[rdate])
                reb_order.append((rdate, pos))
        return reb_events, reb_order

    def run(
        self,
        scores_df: pd.DataFrame,
        rank_fn: RankerFn,
        top_n: int = 15,
        rebalance_mode: str = "let_winners_ride",
        slippage_bps: float = 20.0,
        initial_capital: float = 10000.0,
        rf_daily: Optional[pd.Series] = None,
    ) -> SimulationResult:
        """
        Run full daily-marked simulation using `rank_fn` over `scores_df`.

        Parameters
        ----------
        rebalance_mode:
            `'let_winners_ride'` distributes proceeds of exited holdings across new
            entrants without forced trimming/topping up of retained holdings;
            `'strict_ew'` resets all `top_n` holdings to exact `1 / N` equal weights every month.
        slippage_bps:
            Symmetric one-way execution cost in basis points (e.g., `20.0` bps one-way =
            `40.0` bps round-trip).
        rf_daily:
            Optional daily risk-free rate series (decimal daily return) for Excess-RF Sharpe.
        """
        if rebalance_mode not in ALLOWED_REBALANCE_MODES:
            raise ValueError(f"rebalance_mode must be one of {ALLOWED_REBALANCE_MODES}.")
        strict_ew = rebalance_mode == "strict_ew"
        slip = float(slippage_bps) / 10000.0

        reb_events, reb_order = self._resolve_rebalance_schedule(scores_df, rank_fn, top_n)
        if not reb_order:
            raise ValueError("No overlap between scores_df rebalance dates and prices_df dates.")

        first_t = reb_order[0][1]
        cash = float(initial_capital)
        holdings: Dict[int, List[float]] = {}  # s_idx -> [shares, cost_basis, entry_ord]
        eq_arr = np.full(self.n_days, np.nan, dtype=np.float64)

        turnovers: List[float] = []
        trade_wins = 0
        trade_total = 0
        hold_days_list: List[int] = []

        daily_hhis: List[float] = []
        daily_max_ws: List[float] = []
        max_w_overall = 0.0
        max_w_sym = ""
        max_w_date = ""

        ledger_rows: List[dict] = []
        slot_periods: List[pd.Period] = []
        slot_ret_rows: List[np.ndarray] = []

        C = self.C
        E = self.O if self.execution_price == "open" else self.C
        max_ord = self.max_ord
        final_p = self.final_p
        ords = self.days_ordinal

        reb_positions = [pos for _, pos in reb_order] + [self.n_days - 1]
        reb_ptr = 0

        for t in range(first_t, self.n_days):
            today_ord = ords[t]
            C_t = C[t]
            E_t = E[t]

            # 1. Delisting liquidation check
            for s_idx in list(holdings.keys()):
                h = holdings[s_idx]
                if h[0] <= 0.0:
                    continue
                if max_ord[s_idx] > 0 and today_ord > max_ord[s_idx] + self.delist_grace_days:
                    fp = final_p[s_idx]
                    realized = h[0] * fp * (1.0 - slip)
                    cash += realized
                    trade_total += 1
                    if realized > h[1]:
                        trade_wins += 1
                    hold_days_list.append(int(max_ord[s_idx] - h[2]))
                    del holdings[s_idx]

            # 2. Monthly rebalance
            if t in reb_events:
                rdate, cand_idxs = reb_events[t]
                exec_cache: Dict[int, float] = {}
                for s_idx, h in holdings.items():
                    ep = E_t[s_idx]
                    if math.isnan(ep) or ep <= 0.0:
                        ep = C_t[s_idx]
                    if math.isnan(ep) or ep <= 0.0:
                        ep = h[1] / h[0]
                    exec_cache[s_idx] = float(ep)

                pre_eq = cash + sum(h[0] * exec_cache[s_idx] for s_idx, h in holdings.items())
                sold_val = 0.0
                bought_val = 0.0

                # Pick up to `top_n` tradeable top candidates with valid execution price
                cands: List[int] = []
                for s_idx in cand_idxs:
                    ep = E_t[s_idx]
                    if math.isnan(ep) or ep <= 0.0:
                        ep = C_t[s_idx]
                    if not math.isnan(ep) and ep > 0.0:
                        cands.append(s_idx)
                        exec_cache[s_idx] = float(ep)
                        if len(cands) >= top_n:
                            break

                top_set = set(cands)
                for s_idx in list(holdings.keys()):
                    if s_idx not in top_set:
                        h = holdings[s_idx]
                        realized = h[0] * exec_cache[s_idx] * (1.0 - slip)
                        cash += realized
                        sold_val += realized
                        trade_total += 1
                        if realized > h[1]:
                            trade_wins += 1
                        hold_days_list.append(int(today_ord - h[2]))
                        del holdings[s_idx]

                if cands and (cash > 0.0 or strict_ew):
                    if strict_ew:
                        cur_pv = cash + sum(h[0] * exec_cache[s_idx] for s_idx, h in holdings.items())
                        target_val = cur_pv / float(len(cands))
                        for s_idx in cands:
                            if s_idx in holdings:
                                h = holdings[s_idx]
                                val = h[0] * exec_cache[s_idx]
                                if val > target_val + 1e-6:
                                    excess_val = val - target_val
                                    sh_sell = excess_val / exec_cache[s_idx]
                                    realized = sh_sell * exec_cache[s_idx] * (1.0 - slip)
                                    frac = sh_sell / h[0]
                                    cash += realized
                                    sold_val += realized
                                    h[1] *= (1.0 - frac)
                                    h[0] -= sh_sell
                        avail_cash = max(0.0, cash)
                        for s_idx in cands:
                            val = (holdings[s_idx][0] * exec_cache[s_idx]) if s_idx in holdings else 0.0
                            if val < target_val - 1e-6:
                                deficit = target_val - val
                                inv_amt = min(deficit, avail_cash)
                                if inv_amt > 1e-6:
                                    buy_p = exec_cache[s_idx] * (1.0 + slip)
                                    sh_buy = inv_amt / buy_p
                                    if s_idx not in holdings:
                                        holdings[s_idx] = [sh_buy, inv_amt, float(today_ord)]
                                    else:
                                        holdings[s_idx][0] += sh_buy
                                        holdings[s_idx][1] += inv_amt
                                    cash -= inv_amt
                                    avail_cash -= inv_amt
                                    bought_val += inv_amt
                    else:
                        new_or_empty = [s for s in cands if s not in holdings]
                        targets = new_or_empty if new_or_empty else cands
                        inv_per = cash / float(len(targets))
                        for s_idx in targets:
                            buy_p = exec_cache[s_idx] * (1.0 + slip)
                            sh_buy = inv_per / buy_p
                            if s_idx not in holdings:
                                holdings[s_idx] = [sh_buy, inv_per, float(today_ord)]
                            else:
                                holdings[s_idx][0] += sh_buy
                                holdings[s_idx][1] += inv_per
                            cash -= inv_per
                            bought_val += inv_per

                if t > first_t and pre_eq > 0.0:
                    turnovers.append(0.5 * (sold_val + bought_val) / pre_eq * 100.0)

                # Record period constituent return vector for Monte Carlo delisting stress testing
                next_pos = reb_positions[reb_ptr + 1] if (reb_ptr + 1) < len(reb_positions) else (self.n_days - 1)
                if next_pos > t and cands:
                    row_rets = np.full(top_n, np.nan, dtype=float)
                    for slot_i, s_idx in enumerate(cands[:top_n]):
                        p_start = exec_cache[s_idx]
                        p_end = C[next_pos, s_idx]
                        if math.isnan(p_end):
                            sl = C[t : next_pos + 1, s_idx]
                            valid_sl = sl[~np.isnan(sl)]
                            p_end = float(valid_sl[-1]) if len(valid_sl) > 0 else p_start
                        if p_start > 0.0 and not math.isnan(p_end):
                            row_rets[slot_i] = (p_end / p_start) - 1.0
                    slot_periods.append(self.dates[t].to_period("M"))
                    slot_ret_rows.append(row_rets)
                reb_ptr += 1

                ledger_rows.append(
                    {
                        "rebalance_date": rdate,
                        "execution_date": self.date_strs[t],
                        "n_holdings": len(holdings),
                        "symbols": ",".join(self.symbols[s] for s in cands),
                    }
                )

            # 3. End-of-day mark-to-market + daily concentration telemetry
            cur_eq = cash
            if holdings:
                vals = []
                idxs_d = []
                for s_idx, h in holdings.items():
                    cp = C_t[s_idx]
                    if math.isnan(cp):
                        cp = h[1] / h[0]
                    v = h[0] * float(cp)
                    cur_eq += v
                    vals.append(v)
                    idxs_d.append(s_idx)
                if cur_eq > 0.0:
                    ws = np.array(vals, dtype=float) / cur_eq
                    hhi = float(np.sum(ws ** 2))
                    mw_i = int(np.argmax(ws))
                    mw_val = float(ws[mw_i]) * 100.0
                    daily_hhis.append(hhi)
                    daily_max_ws.append(mw_val)
                    if mw_val > max_w_overall:
                        max_w_overall = mw_val
                        max_w_sym = self.symbols[idxs_d[mw_i]]
                        max_w_date = self.date_strs[t]
            eq_arr[t] = cur_eq

        # Close open trades cleanly for win-rate statistics
        for s_idx, h in holdings.items():
            cp = C[-1, s_idx]
            if math.isnan(cp):
                cp = final_p[s_idx]
            if math.isnan(cp):
                cp = h[1] / h[0]
            realized = h[0] * float(cp)
            trade_total += 1
            if realized > h[1]:
                trade_wins += 1
            hold_days_list.append(int(ords[-1] - h[2]))

        eq_ser = pd.Series(eq_arr[first_t:], index=self.dates[first_t:], name="portfolio_value")
        dret = eq_ser.pct_change().dropna()
        try:
            mret = (1.0 + dret).resample("ME").prod() - 1.0
        except Exception:
            mret = (1.0 + dret).resample("M").prod() - 1.0
        mret.index = mret.index.to_period("M")

        yrs = (eq_ser.index[-1] - eq_ser.index[0]).days / 365.25
        roi = ((eq_ser.iloc[-1] / eq_ser.iloc[0]) - 1.0) * 100.0
        cagr = ((eq_ser.iloc[-1] / eq_ser.iloc[0]) ** (1.0 / yrs) - 1.0) * 100.0 if yrs > 0 else 0.0
        ann_vol = float(dret.std(ddof=1) * math.sqrt(252.0) * 100.0) if len(dret) > 1 else 0.0
        raw_sharpe = float((dret.mean() / dret.std(ddof=1)) * math.sqrt(252.0)) if dret.std(ddof=1) > 0 else 0.0
        if rf_daily is not None:
            rf_aligned = rf_daily.reindex(dret.index).fillna(0.0)
            exc_d = dret - rf_aligned
            exc_sharpe = float((exc_d.mean() / exc_d.std(ddof=1)) * math.sqrt(252.0)) if exc_d.std(ddof=1) > 0 else 0.0
        else:
            exc_sharpe = None

        cmax = eq_ser.cummax()
        max_dd = float(((eq_ser / cmax) - 1.0).min() * 100.0)
        calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

        metrics: Dict[str, object] = {
            "n_trading_days": int(len(eq_ser)),
            "n_months": int(len(mret)),
            "roi_pct": round(roi, 2),
            "cagr_pct": round(cagr, 2),
            "ann_vol_pct": round(ann_vol, 2),
            "raw_daily_sharpe": round(raw_sharpe, 3),
            "exc_rf_daily_sharpe": round(exc_sharpe, 3) if exc_sharpe is not None else None,
            "max_dd_pct": round(max_dd, 2),
            "calmar": round(calmar, 3),
            "avg_monthly_turnover_pct": round(float(np.mean(turnovers)), 2) if turnovers else 0.0,
            "total_trades": int(trade_total),
            "win_rate_pct": round(100.0 * trade_wins / max(trade_total, 1), 1),
            "avg_hold_days": round(float(np.mean(hold_days_list)), 1) if hold_days_list else 0.0,
        }

        concentration: Dict[str, object] = {}
        if daily_max_ws:
            mean_hhi = float(np.mean(daily_hhis))
            max_hhi = float(np.max(daily_hhis))
            concentration = {
                "max_single_weight_pct": round(max_w_overall, 2),
                "max_single_symbol": max_w_sym,
                "max_single_date": max_w_date,
                "daily_max_w_p50_pct": round(float(np.percentile(daily_max_ws, 50)), 2),
                "daily_max_w_p90_pct": round(float(np.percentile(daily_max_ws, 90)), 2),
                "daily_max_w_p99_pct": round(float(np.percentile(daily_max_ws, 99)), 2),
                "mean_hhi": round(mean_hhi, 4),
                "mean_effective_n": round(1.0 / mean_hhi, 2) if mean_hhi > 0 else 0.0,
                "max_hhi": round(max_hhi, 4),
                "min_effective_n": round(1.0 / max_hhi, 2) if max_hhi > 0 else 0.0,
            }

        const_df = pd.DataFrame(
            slot_ret_rows,
            index=pd.PeriodIndex(slot_periods, freq="M") if slot_periods else pd.PeriodIndex([], freq="M"),
            columns=[f"slot_{i + 1}" for i in range(top_n)],
        )
        ledger_df = pd.DataFrame(ledger_rows)

        return SimulationResult(
            rebalance_mode=rebalance_mode,
            slippage_bps=float(slippage_bps),
            top_n=int(top_n),
            equity_curve=eq_ser,
            daily_returns=dret,
            monthly_returns=mret,
            constituent_monthly_returns=const_df,
            holdings_history=ledger_df,
            metrics=metrics,
            concentration=concentration,
        )
