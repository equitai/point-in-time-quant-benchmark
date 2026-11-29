"""Point-in-Time Quantitative Equity Evaluation Benchmark."""

from .ranking import RANKERS, RankerFn, get_ranker, register_ranker
from .simulator import PortfolioSimulator, SimulationResult
from .ff6_hac import compute_factor_regression, compute_ff6_hac, paired_spread_hac
from .dsr import compute_dsr, compute_psr, expected_max_sharpe
from .mc_delisting import run_mc_delisting_stress

__all__ = [
    "RANKERS",
    "RankerFn",
    "register_ranker",
    "get_ranker",
    "PortfolioSimulator",
    "SimulationResult",
    "compute_factor_regression",
    "compute_ff6_hac",
    "paired_spread_hac",
    "compute_psr",
    "compute_dsr",
    "expected_max_sharpe",
    "run_mc_delisting_stress",
]
