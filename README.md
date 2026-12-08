# Point-in-Time Quantitative Equity Evaluation Benchmark

[![DOI](https://img.shields.io/badge/Zenodo_DOI-10.5281%2Fzenodo.24654613-blue)](https://doi.org/10.5281/zenodo.24654613)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Dataset-FFD21E)](https://huggingface.co/datasets/equitai/point-in-time-us-equity-fundamental-scores)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Dataset_Usability_10.0-20BEFF)](https://www.kaggle.com/datasets/equitai/point-in-time-us-equity-fundamental-scores)
[![Kaggle Starter Notebook](https://img.shields.io/badge/Kaggle-Starter_Notebook_(yfinance%20%2B%20pandas--ta)-20BEFF)](https://www.kaggle.com/code/equitai/can-you-beat-coarse-4d-ranking-starter)
[![License: MIT / CC-BY-4.0](https://img.shields.io/badge/License-MIT%20%7C%20CC--BY--4.0-green)](LICENSE)

Companion open-source evaluation suite and lagged sample dataset for:

> **"Coarse Two-Stage Fundamental Ranking Outperforms Continuous Scoring and Standalone Rolling ML in U.S. Equities (2014–2026)"**<br>
> *Working Paper (November 2026) — EquitAI Research*<br>
> **Paper (PDF):** [Zenodo DOI 10.5281/zenodo.24654613](https://doi.org/10.5281/zenodo.24654613) | **Research Blog:** [equitai.io](https://equitai.io/blog/coarse-fundamental-ranking-research-paper-open-source-benchmark) | **Website:** [equitai.io](https://equitai.io) | **Contact:** `research@equitai.io`

---

## Resources & Distribution

- **Hugging Face Dataset:** https://huggingface.co/datasets/equitai/point-in-time-us-equity-fundamental-scores
- **Kaggle Dataset (Usability 10.0):** https://www.kaggle.com/datasets/equitai/point-in-time-us-equity-fundamental-scores
- **Kaggle Starter Notebook (`yfinance` + `pandas-ta`):** https://www.kaggle.com/code/equitai/can-you-beat-coarse-4d-ranking-starter
- **Local / Colab Notebook:** [`notebooks/beat_the_4d_baseline_starter.ipynb`](notebooks/beat_the_4d_baseline_starter.ipynb)

### Two-Track Community Challenge ("Can You Beat Coarse 4D Ranking?")
- **Track 1 — Pure Signal Challenge (Apples-to-Apples Monthly):** Strict monthly rebalance, Top-15 equal-weight or *Let Winners Ride*, `0.20%` per side (`40 bps` round-trip) slippage, strict `t-1` lag on all technical indicators.
- **Track 2 — Open Overlay & Daily Risk Management:** Use monthly 4D scores as the fundamental anchor and test rank exit buffers, stop-loss/take-profit rules, regime filters, weight trims, or quarterly rebalancing while applying `0.20%` per side (`40 bps` round-trip) slippage to every extra trade, holding **`15` stocks** whenever invested (no single-stock concentration), and enforcing strict `t-1` lag on all daily indicators.

### Data Provenance & Why Pre-Computed Scores?

All 5 fundamental pillar scores (`V`, `G`, `Q`, `S`, `I`) and composite rankings (`int_4d`, `cont_4d`) are computed strictly from standardized financial statement data derived from SEC 10-K and 10-Q filings via a licensed data vendor, using strict publication lags and dynamic peer group distributions.

To comply with vendor redistribution terms under CC-BY-4.0 and to protect proprietary factor weights, this open benchmark releases the lagged monthly pillar scores rather than raw accounting tables or price histories. Full methodology, ablation tests, and limitations (including as-restated filing caveats) are documented in the companion 20-page working paper on Zenodo (`10.5281/zenodo.24654613`). Because historical pre-computed scores should never be taken on faith, EquitAI also publishes a live monthly salted SHA-256 commit-reveal ledger on GitHub starting December 2026 so forward selections can be independently audited.

---

## Executive Summary (3-Minute Read)

Evaluating `1,438` historical constituents of the S&P 500, S&P 400 MidCap, and Nasdaq-100 across `12.5` years (`Jan 2, 2014 – Jul 17, 2026`; `3,153` trading days; `151` monthly rebalances) using SEC filing-dated financial statements and **zero sell-side analyst forecasts**, we document three core empirical findings alongside four explicit methodological limitations:

### Core Findings
1. **Coarse Two-Stage Selection Beats Unrounded Composites & Rolling ML:** Quantizing four operating pillars (`V`: Valuation, `G`: Growth, `Q`: Quality, `S`: Financial Strength) onto a `1–10` scale compresses the cross-section into `37` integer levels (`Int_4D`, `10–100`) and triggers rank-15 ties in `88.1%` of months (`133 / 151`, median tie-group `10.0`). Applying Quality-first tie-breaking (`Int_4D Q->S->G`) delivers **`25.56%` gross CAGR (`23.19%` net at 40 bps round-trip)**, daily excess-RF Sharpe **`1.064` gross / `0.977` net**, and Newey–West HAC (`L = 6`) **Fama–French 6-Factor (FF6) alpha of `+12.26%/yr` gross (`t = 3.59***`) / `+10.10%/yr` net (`t = 2.98***`)**, outperforming unrounded continuous scoring (`Cont_Full_4D`: `22.37%` CAGR, FF6 `+9.72%`) by **`+2.72%/yr` (`t = 2.62***`, `p = 0.0088`)**.
2. **Mechanism Identification (Two-Stage Band + Quality-First Sort):** Pure integer rounding with random tie-breaking is statistically insignificant alone (`+1.03%/yr`, `t = 1.30`, `p = 0.192`), whereas forming an explicit **continuous top-K candidate band without rounding (`K = 22` in core; `K = 22–25` in OOS)** and re-ranking via `Q->S->G` eliminates the core-universe gap (`−1.00%/yr`, `p = 0.584`) and generates **`+11.27%` to `+12.68%/yr` FF6 active spreads (`t = 2.43**`–`3.09***`)** on untouched non-index U.S. equities (`≥ $1.0B`). Across all `24` (`4!`) lexicographic tie-break permutations of `{V, G, Q, S}`, every ordering yields `>10%` annualized FF6 alpha (`t ≥ 2.99***`), with Quality-first (`Q->*`) leading both in-sample and out-of-sample.
3. **Tail Concentration, Standalone ML Deficit & Equal-Weight Robustness:** Full-universe monthly Spearman Rank IC across `~922` active stocks is modest (`+0.0111`, `t = 1.44`) and unhedged decile `10 − 1` spreads hover near zero, showing that alpha concentrates in the extreme upper selection tail (`Top 15 / ~1.6%`). Consistent with low broad cross-sectional signal-to-noise ratios, standalone rolling GBDT ensembles trail SPY (`FF6 alpha −2.00%` to `+0.01%`, trailing `Int_4D` by `0.59–0.62` in monthly Sharpe, 5,000-rep block-bootstrap `p ≤ 0.027`), while 32 rolling ML hybrids add no detectable edge (`+0.68%/yr` in favor of pure `Int_4D`, `t = 0.76`). Enforcing **strict monthly `1/15` (`6.67%`) equal-weight rebalancing** preserves `24.80%` gross / `22.31%` net CAGR and **`+11.68%` gross (`t = 3.57***`) / `+9.42%` net (`t = 2.92***`) FF6 alpha** (paired difference vs. *Let Winners Ride* `p = 0.427`).

### Honest Caveats & Limitations
1. **Temporal Concentration (`2014–2022` Net FF6 `t ≈ 1.0`):** Across the initial 9-year window (`2014–2022`, `108` months), net 40 bps RT FF6 alpha is positive (`+2.46%` to `+2.74%/yr`) but statistically insignificant (`t = 1.01–1.05`; gross `+4.47%` to `+4.74%`, `t = 1.80*–1.81*`), and `2023–2026` accounts for `~57%` of full-sample log-wealth.
2. **Restated Fundamentals & Current Sector Mapping:** Although `96.66%` of matched firm-months enforce observed SEC filing dates and universal 90-day reporting-lag overrides preserve `+8.97%/yr` gross FF6 alpha (`t = 2.19**`), historical commercial records reflect *as-restated* figures and current sector assignments rather than strictly *as-first-reported* archival snapshots.
3. **Conservative Stress DSR (`81.9%–83.9%`):** While empirical Deflated Sharpe Ratios across `M = 178` historical trials exceed `95%` on net active spreads vs. SPY (`95.45%–96.20%`), imposing a strict uncorrelated cross-trial dispersion floor (`σ_m = 0.05`) yields a conservative Stress DSR of **`81.94%–83.91%`** (below the 95% threshold).
4. **Equal Sub-Weight Parity Out-of-Sample (`1/K`):** Equal `1/K` sub-metric weighting (`EqSubW_4D`) matches calibrated sub-weights on untouched non-index equities `≥ $1.0B` (`FF6 active spread +7.05%/yr` vs. `+6.90%/yr` for calibrated `Int_4D Q->S->G`) and outperforms in smaller `≥ $500M` non-index tiers (`+388.1%` vs. `+223.8%` gross ROI), demonstrating that fine sub-metric weights carry in-sample sensitivity.

---

## Manuscript Visual Overview

### Cumulative Wealth & Underwater Drawdowns (2014–2026)
![Cumulative Wealth and Drawdowns](assets/fig1_cumulative_wealth_drawdown.png)

### Structural Ablation Ladder: CAGR & Newey–West HAC6 FF6 Alpha
![Structural Ablation Ladder](assets/fig2_ablation_ladder_ff6_alpha.png)

### 2022 Bear-Market Trajectory & Fundamental Sector Rotation
![2022 Bear Market and Sector Rotation](assets/fig3_2022_bear_and_sector_rotation.png)

### Multi-Dimensional Robustness Quadrant (Friction, MC Delisting, OOS, LOSO)
![Multi-Dimensional Robustness Quadrant](assets/fig4_robustness_quadrant.png)

---

## Repository Structure

```text
point-in-time-quant-benchmark/
├── assets/                       # Publication figures (300 DPI PNG)
├── data/
│   ├── DATA_LICENSE.md           # CC-BY-4.0 license for pre-computed sample scores
│   └── sample_2018_2023_scores.csv.gz  # 72 months, 1,234 tickers, 68,420 rows (incl. delistings)
├── examples/
│   └── custom_ranker_template.py # Drop-in custom weighted & external-ML hybrid ranker plugins
├── ledger/
│   ├── README.md                 # Monthly salted SHA-256 commit-reveal OOS protocol (Dec 2026+)
│   └── verify_ledger.py          # Standalone cryptographic verifier
├── notebooks/
│   └── beat_the_4d_baseline_starter.ipynb  # Interactive yfinance + pandas-ta Track 1 & Track 2 sandbox
├── scripts/
│   └── fetch_yfinance_demo.py    # Optional yfinance helper for BYOP pipeline smoke tests ONLY
├── src/
│   ├── ranking.py                # Built-in rankers, 24 permutations, tie-group stats & RANKERS API
│   ├── simulator.py              # Daily MTM simulator (Let Winners Ride & Strict Monthly 1/15 EW)
│   ├── ff6_hac.py                # Newey-West HAC (L=6) CAPM/FF3/C4/FF5/FF6 & paired spread tests
│   ├── dsr.py                    # Bailey & Lopez de Prado (2014) PSR, DSR, and Stress DSR
│   └── mc_delisting.py           # 1,000-seed Monte Carlo synthetic delisting/bankruptcy stress test
├── CITATION.cff                  # Machine-readable citation metadata (CFF 1.2.0)
├── LICENSE                       # MIT License (code)
├── requirements.txt              # Minimal dependencies: numpy, pandas, scipy, statsmodels
└── run_benchmark.py              # CLI entry point (Offline Audit default & BYOP simulation mode)
```

---

## Quickstart & Three Usage Modes

### Installation
```bash
git clone https://github.com/equitai/point-in-time-quant-benchmark.git
cd point-in-time-quant-benchmark
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Mode 1 — Offline Score Audit (Zero External Data)
Audits the bundled `2018–2023` sample dataset directly: verifies delisted ticker coverage (`SIVB`, `FRC`, `SBNY`, `BBBY`), boundary tie-group telemetry, Top-15 portfolio overlaps across `Int_4D`, `Cont_Full_4D`, Top-K (`K = 22`) selection bands, `5D`, all `24` permutations, the custom ranker plugin, and runs deterministic self-checks across `simulator.py`, `ff6_hac.py`, `dsr.py`, and `mc_delisting.py`.

```bash
python run_benchmark.py
```

### Mode 2 — Custom / Hybrid Ranker Plugin Interface
Every selector adheres to the standardized plugin contract (designed for external quantitative evaluation, custom weights, or ML blend experiments):

```python
def rank_fn(month_df: pd.DataFrame, top_n: int = 15) -> list[str]:
    ...
```

Run the two ready-to-adapt plugin templates (`custom_weighted_ranker` and `hybrid_external_signal_ranker`):

```bash
python examples/custom_ranker_template.py
```

Or register your own callable in `src.ranking.RANKERS`:

```python
from src.ranking import register_ranker

def my_alpha_ranker(month_df, top_n=15):
    return month_df.sort_values(["int_4d", "Q", "symbol"], ascending=[False, False, True])["symbol"].head(top_n).tolist()

register_ranker("my_ranker", my_alpha_ranker)
```

### Mode 3 — Bring-Your-Own-Prices (BYOP) Full Simulation & Stress Test
No raw vendor prices or financial statements are redistributed in this repository. Supply your own delisting-inclusive point-in-time total-return price CSV with columns `(date, symbol, open, adj_close)` in consistent split/dividend-adjusted units, plus an optional Fama–French 6-Factor monthly CSV (`date, Mkt-RF, SMB, HML, RMW, CMA, MOM, RF`):

```bash
python run_benchmark.py \
  --prices /path/to/pit_prices.csv \
  --ff6 /path/to/ff6_monthly.csv \
  --ranker int4d_qsg \
  --rebalance strict_ew \
  --slippage-bps 20 \
  --mc-seeds 1000
```

Supported `--ranker` options include `int4d_qsg`, `int4d_qisg`, `int4d_alpha`, `cont4d`, `cont4d_band22_qsg`, `cont4d_band22_qisg`, `5d`, or any `4!` permutation string (e.g., `Q->G->S->V`).

#### Optional Pipeline Smoke Test via `yfinance` (Survivorship-Biased Warning)
> **CRITICAL SURVIVORSHIP BIAS WARNING:** Yahoo Finance excludes delisted, bankrupt, and acquired equities (including `SIVB`, `FRC`, `SBNY`, and `BBBY` in the 2018–2023 score dataset). The optional script `scripts/fetch_yfinance_demo.py` downloads `demo_prices_survivorship_biased.csv` (gitignored) **strictly to test local BYOP pipeline execution**. Never use Yahoo Finance prices to validate or compare empirical strategy returns.

```bash
pip install yfinance
python scripts/fetch_yfinance_demo.py --max-tickers 200
python run_benchmark.py --prices demo_prices_survivorship_biased.csv --rebalance let_winners_ride --slippage-bps 20
```

---

## Sample Data Dictionary (`data/sample_2018_2023_scores.csv.gz`)

- **Coverage:** `72` monthly rebalances (`2018-01-01` through `2023-12-01`), `1,234` unique U.S. historical index constituents, `68,420` firm-month rows, `0` missing values (`NaN`).
- **Delisted Inclusion:** Explicitly retains companies that exited or failed before the end of 2023 (e.g., `SIVB` through `2023-03-01`, `FRC` through `2023-05-01`, `SBNY` through `2023-03-01`, `BBBY` through `2020-06-01`).

| Column | Type | Range / Precision | Definition |
|---|---|---|---|
| `rebalance_date` | `str` | `2018-01-01` .. `2023-12-01` | Monthly snapshot date (`YYYY-MM-01`); rankings rely strictly on filings observed on or before this date. |
| `symbol` | `str` | `1–5` chars | Historical constituent ticker active at `rebalance_date`. |
| `V` | `int` | `1–10` | Valuation pillar score (higher = cheaper relative/fundamental valuation). |
| `G` | `int` | `1–10` | Growth & Momentum pillar score (higher = stronger realized growth/acceleration). |
| `Q` | `int` | `1–10` | Operating Quality pillar score (margins, capital efficiency, cash conversion). |
| `S` | `int` | `1–10` | Financial Strength pillar score (liquidity, leverage, interest/cash-flow coverage). |
| `I` | `int` | `1–10` | Auxiliary dividend Income pillar score (excluded from 4D core composites; used in `5D` and `Q->I->S->G` tie-breaking). |
| `int_4d` | `int` | `10–100` (`37` discrete levels) | Coarse four-pillar integer composite: `floor(((V + G + Q + S) / 4) * 10 + 0.5)`. |
| `cont_4d` | `float` | `10.0000–100.0000` (`4` decimals) | Unrounded fully continuous four-pillar composite baseline (`Cont_Full_4D`). |

---

## Live Out-of-Sample Cryptographic Ledger

Starting with the **December 2026** monthly rebalance, EquitAI Research publishes salted SHA-256 pre-trade roster commitments under [`ledger/`](ledger/README.md) before the first trading session's market open, followed by **3-month delayed reveals** (`2026-12` revealed in `2027-03`, matching equitai.io's 3-month transparency window) verifiable via:

```bash
python ledger/verify_ledger.py
```

### Need Live 2026 Scores via API or MCP?

This open benchmark intentionally covers the lagged 2018-2023 research window. If you would like programmatic access to live 5-pillar Stock DNA summaries or SEC filing intelligence via a REST API or a Claude/Cursor MCP server, please upvote or comment in [GitHub Discussions](https://github.com/equitai/point-in-time-quant-benchmark/discussions) or reach out at `research@equitai.io`. We prioritize developer integrations directly based on community demand.

---

## License & Citation

- **Source Code (`src/`, `examples/`, `scripts/`, `ledger/`, `run_benchmark.py`):** Released under the [MIT License](LICENSE).
- **Pre-Computed Sample Scores (`data/sample_2018_2023_scores.csv.gz`):** Released under [CC-BY-4.0](data/DATA_LICENSE.md).

If you use this software or sample dataset in your research, please cite:

```bibtex
@misc{equitai2026coarse,
  author       = {{EquitAI Research}},
  title        = {Coarse Two-Stage Fundamental Ranking Outperforms Continuous Scoring and Standalone Rolling ML in U.S. Equities (2014--2026)},
  year         = {2026},
  month        = nov,
  doi          = {10.5281/zenodo.24654613},
  note         = {Working Paper. Companion open-source benchmark suite},
  url          = {https://github.com/equitai/point-in-time-quant-benchmark}
}
```
