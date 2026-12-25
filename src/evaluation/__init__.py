"""Evaluation module — lazy imports so missing optional deps don't break tests."""

from .metrics.regression_metrics import RegressionMetrics
from .metrics.trading_metrics import TradingMetrics

# Optional heavy imports — only fail at call time, not import time
try:
    from .metrics.statistical_tests import StatisticalTests
except ImportError:
    StatisticalTests = None

try:
    from .benchmarks.benchmark_models import BenchmarkModels
except ImportError:
    BenchmarkModels = None

try:
    from .reporters.results_reporter import ResultsReporter
except ImportError:
    ResultsReporter = None

__all__ = [
    "RegressionMetrics",
    "TradingMetrics",
    "StatisticalTests",
    "BenchmarkModels",
    "ResultsReporter",
]
