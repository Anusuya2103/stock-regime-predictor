"""Benchmark models — arch/statsmodels are optional at import time."""

try:
    from .benchmark_models import BenchmarkModels
    __all__ = ["BenchmarkModels"]
except ImportError:
    BenchmarkModels = None
    __all__ = []
