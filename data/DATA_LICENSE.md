# Sample Dataset License (CC-BY-4.0)

The pre-computed sample scoring dataset in `data/sample_2018_2023_scores.csv.gz` is licensed under the **Creative Commons Attribution 4.0 International License (CC-BY-4.0)**.

Full license text: https://creativecommons.org/licenses/by/4.0/legalcode

## Scope & Provenance Notice

1. **Pre-Computed Feature Release Only:** The dataset contains ticker-level monthly pre-computed fundamental pillar scores (`V`, `G`, `Q`, `S`, `I` on a `1–10` integer scale), the unweighted four-pillar integer composite `int_4d` (`10–100`), and the unrounded continuous composite `cont_4d` for active historical U.S. index constituents (`2018-01-01` through `2023-12-01`, 72 monthly rebalances, including subsequent delistings and index demotions).
2. **No Vendor Redistribution:** Zero underlying market prices, returns, exchange volumes, or vendor financial statement line items are redistributed in this repository. Users wishing to run full return simulations must supply their own point-in-time market price series (`Bring-Your-Own-Prices`).
3. **Attribution:** If you use this dataset in academic research, benchmarks, or derived software, please cite:
   > EquitAI Research (2026). *Coarse Two-Stage Fundamental Ranking Outperforms Continuous Scoring and Standalone Rolling ML in U.S. Equities (2014–2026)*. Working Paper. DOI: 10.5281/zenodo.24654613. https://github.com/equitai/point-in-time-quant-benchmark
