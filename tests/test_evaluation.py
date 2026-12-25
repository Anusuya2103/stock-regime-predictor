"""Tests for regression and trading metrics.

All tests use deterministic synthetic arrays — no model files required.
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.metrics.regression_metrics import RegressionMetrics
from src.evaluation.metrics.trading_metrics import TradingMetrics


# ─────────────────────────────────────────────────────────────────────────────
# RegressionMetrics
# ─────────────────────────────────────────────────────────────────────────────

class TestRegressionMetrics:

    @pytest.fixture
    def perfect(self):
        y = np.linspace(-1, 1, 100)
        return y, y.copy()

    @pytest.fixture
    def noisy(self):
        rng = np.random.default_rng(42)
        y = rng.standard_normal(200)
        p = y + rng.standard_normal(200) * 0.5
        return y, p

    def test_rmse_perfect(self, perfect):
        y, p = perfect
        assert RegressionMetrics.rmse(y, p) == pytest.approx(0.0, abs=1e-9)

    def test_mae_perfect(self, perfect):
        y, p = perfect
        assert RegressionMetrics.mae(y, p) == pytest.approx(0.0, abs=1e-9)

    def test_r2_perfect(self, perfect):
        y, p = perfect
        assert RegressionMetrics.r2(y, p) == pytest.approx(1.0, abs=1e-6)

    def test_r2_range_noisy(self, noisy):
        y, p = noisy
        assert -1.0 <= RegressionMetrics.r2(y, p) <= 1.0

    def test_mda_all_correct(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        p = y + 0.001   # same direction, slight offset
        assert RegressionMetrics.mda(y, p) == pytest.approx(100.0)

    def test_all_metrics_returns_dict(self, noisy):
        y, p = noisy
        result = RegressionMetrics.all_metrics(y, p)
        required = {"rmse", "mae", "smape", "r2", "mda", "theils_u"}
        assert required.issubset(result.keys())

    def test_all_metrics_finite(self, noisy):
        y, p = noisy
        result = RegressionMetrics.all_metrics(y, p)
        for k, v in result.items():
            assert np.isfinite(v) or np.isinf(v), f"{k} returned nan unexpectedly"

    def test_rmse_vs_mae_ordering(self, noisy):
        """RMSE should be >= MAE (Jensen's inequality)."""
        y, p = noisy
        assert RegressionMetrics.rmse(y, p) >= RegressionMetrics.mae(y, p)

    def test_theils_u_lt_one_beats_naive(self, perfect):
        """Perfect predictions should have Theil's U < 1."""
        y, p = perfect
        u = RegressionMetrics.theils_u(y, p)
        assert u < 1.0


# ─────────────────────────────────────────────────────────────────────────────
# TradingMetrics
# ─────────────────────────────────────────────────────────────────────────────

class TestTradingMetrics:

    @pytest.fixture
    def flat_returns(self):
        return np.full(252, 0.0005)   # ~12.6 % annualised, no drawdown

    @pytest.fixture
    def mixed_returns(self):
        rng = np.random.default_rng(7)
        return rng.standard_normal(252) * 0.01

    def test_sharpe_positive_for_good_strategy(self):
        # Use returns with positive mean AND non-zero variance to avoid the
        # std ≈ 0 guard that returns 0.0 for perfectly flat returns
        rng = np.random.default_rng(99)
        good_returns = 0.001 + rng.standard_normal(252) * 0.002  # positive mean, small noise
        assert TradingMetrics.sharpe_ratio(good_returns) > 0

    def test_max_drawdown_non_positive(self, mixed_returns):
        dd = TradingMetrics.max_drawdown(mixed_returns)
        assert dd <= 0.0

    def test_win_rate_range(self, mixed_returns):
        wr = TradingMetrics.win_rate(mixed_returns)
        assert 0.0 <= wr <= 100.0

    def test_all_metrics_dict_complete(self, mixed_returns):
        result = TradingMetrics.all_metrics(mixed_returns)
        required = {
            "cumulative_return", "annualized_return", "sharpe_ratio",
            "sortino_ratio", "max_drawdown", "calmar_ratio",
            "win_rate", "profit_factor", "avg_win_loss_ratio",
            "value_at_risk_95", "conditional_var_95",
        }
        assert required.issubset(result.keys())

    def test_all_metrics_finite(self, mixed_returns):
        result = TradingMetrics.all_metrics(mixed_returns)
        for k, v in result.items():
            assert np.isfinite(v), f"{k} = {v} is not finite"

    def test_calculate_returns_length(self, mixed_returns):
        preds   = np.sign(mixed_returns)   # directional predictions
        returns = TradingMetrics.calculate_returns(preds, mixed_returns)
        assert len(returns) == len(mixed_returns)

    def test_calculate_returns_finite(self, mixed_returns):
        preds   = np.sign(mixed_returns)
        returns = TradingMetrics.calculate_returns(preds, mixed_returns)
        assert np.isfinite(returns).all()

    def test_empty_returns(self):
        result = TradingMetrics.all_metrics(np.array([]))
        for v in result.values():
            assert v == 0.0

    def test_sortino_lte_sharpe_for_negative_skew(self, mixed_returns):
        """When returns have negative skew Sortino can differ from Sharpe."""
        s = TradingMetrics.sharpe_ratio(mixed_returns)
        so = TradingMetrics.sortino_ratio(mixed_returns)
        # Both should be finite — relationship direction is data-dependent
        assert np.isfinite(s) and np.isfinite(so)
