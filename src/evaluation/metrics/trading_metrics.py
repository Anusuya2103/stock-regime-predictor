"""
Trading-specific metrics for strategy evaluation.

Note on `calculate_returns`:
  The model predicts standardized close prices (StandardScaler output) across
  multiple tickers/dates stored as flat sequences — NOT a single continuous
  price series. Therefore we use a *direction-based* simulation:
    - signal  = sign(predicted)   → +1 long, -1 short
    - outcome = sign(actual)      → did market move in that direction?
    - return  = signal × tanh(actual / σ) × unit_move
  This keeps returns in a realistic daily-move range and avoids the divide-
  by-near-zero / inf explosion that occurs when naively treating
  scaled values as prices.
"""

import numpy as np
from typing import Dict


class TradingMetrics:
    """Trading strategy performance metrics."""

    # Assumed daily move magnitude when simulating standardized-value sequences.
    # 0.01 = 1%, a realistic average absolute daily move for equities.
    _UNIT_MOVE: float = 0.01

    @staticmethod
    def calculate_returns(
        predictions: np.ndarray,
        actuals: np.ndarray,
        unit_move: float = 0.01,
    ) -> np.ndarray:
        """
        Simulate strategy returns from model predictions and actual values.

        Works correctly whether actuals are:
          - Standardized/scaled values (multi-ticker flat sequences)
          - Raw percentage returns

        Strategy: go long when prediction is positive, short when negative.
        Return magnitude is proportional to the actual value, compressed via
        tanh so extreme outliers don't dominate.

        Args:
            predictions: Model output array (any scale).
            actuals:     Ground-truth array (same length, any scale).
            unit_move:   Baseline return magnitude (default 0.01 = 1 %).

        Returns:
            Array of per-step strategy returns.
        """
        predictions = np.asarray(predictions, dtype=float).flatten()
        actuals = np.asarray(actuals, dtype=float).flatten()
        min_len = min(len(predictions), len(actuals))
        predictions = predictions[:min_len]
        actuals = actuals[:min_len]

        # Signal: +1 (long) or -1 (short); 0 stays flat
        signals = np.sign(predictions)

        # Normalise actuals to a consistent [-1, 1] scale, then apply unit_move
        sigma = np.std(actuals)
        if sigma < 1e-10:
            sigma = 1.0
        normalised = np.tanh(actuals / sigma)
        strategy_returns = signals * normalised * unit_move

        return strategy_returns

    # ------------------------------------------------------------------
    # Individual metric methods
    # ------------------------------------------------------------------

    @staticmethod
    def cumulative_return(returns: np.ndarray) -> float:
        """Cumulative compounded return (decimal, e.g. 0.25 = 25 %)."""
        returns = np.asarray(returns, dtype=float)
        if len(returns) == 0:
            return 0.0
        clipped = np.clip(returns, -0.5, 0.5)
        return float(np.prod(1.0 + clipped) - 1.0)

    @staticmethod
    def annualized_return(
        returns: np.ndarray, periods_per_year: int = 252
    ) -> float:
        """Annualized return (decimal)."""
        returns = np.asarray(returns, dtype=float)
        if len(returns) == 0:
            return 0.0
        total = TradingMetrics.cumulative_return(returns)
        n_years = len(returns) / periods_per_year
        if n_years <= 0:
            return 0.0
        base = max(1.0 + total, 1e-10)
        return float(base ** (1.0 / n_years) - 1.0)

    @staticmethod
    def sharpe_ratio(
        returns: np.ndarray,
        risk_free_rate: float = 0.02,
        periods_per_year: int = 252,
    ) -> float:
        """Annualized Sharpe ratio."""
        returns = np.asarray(returns, dtype=float)
        if len(returns) < 2:
            return 0.0
        excess = returns - risk_free_rate / periods_per_year
        std = np.std(excess, ddof=1)
        if std < 1e-10 or not np.isfinite(std):
            return 0.0
        return float(np.sqrt(periods_per_year) * np.mean(excess) / std)

    @staticmethod
    def sortino_ratio(
        returns: np.ndarray,
        risk_free_rate: float = 0.02,
        periods_per_year: int = 252,
    ) -> float:
        """Annualized Sortino ratio (uses downside deviation only)."""
        returns = np.asarray(returns, dtype=float)
        if len(returns) < 2:
            return 0.0
        excess = returns - risk_free_rate / periods_per_year
        downside = excess[excess < 0]
        if len(downside) == 0:
            mean_excess = float(np.mean(excess))
            return float(np.sqrt(periods_per_year) * mean_excess) if mean_excess > 0 else 0.0
        dstd = np.std(downside, ddof=1)
        if dstd < 1e-10 or not np.isfinite(dstd):
            return 0.0
        return float(np.sqrt(periods_per_year) * np.mean(excess) / dstd)

    @staticmethod
    def max_drawdown(returns: np.ndarray) -> float:
        """Maximum drawdown (negative decimal, e.g. -0.15 = -15 %)."""
        returns = np.asarray(returns, dtype=float)
        if len(returns) == 0:
            return 0.0
        clipped = np.clip(returns, -0.5, 0.5)
        cumulative = np.cumprod(1.0 + clipped)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / (running_max + 1e-10)
        return float(np.min(drawdown))

    @staticmethod
    def calmar_ratio(
        returns: np.ndarray, periods_per_year: int = 252
    ) -> float:
        """Calmar ratio (annualized return / |max drawdown|). Returns 0 if no drawdown."""
        returns = np.asarray(returns, dtype=float)
        ann_ret = TradingMetrics.annualized_return(returns, periods_per_year)
        max_dd = abs(TradingMetrics.max_drawdown(returns))
        if max_dd < 1e-10:
            return 0.0
        return float(ann_ret / max_dd)

    @staticmethod
    def win_rate(returns: np.ndarray) -> float:
        """Percentage of periods with positive returns (0–100)."""
        returns = np.asarray(returns, dtype=float)
        if len(returns) == 0:
            return 0.0
        return float((returns > 0).sum() / len(returns) * 100.0)

    @staticmethod
    def profit_factor(returns: np.ndarray) -> float:
        """Gross profit / gross loss. Returns 0 if no losses."""
        returns = np.asarray(returns, dtype=float)
        profits = float(returns[returns > 0].sum())
        losses = float(abs(returns[returns < 0].sum()))
        if losses < 1e-10:
            return profits if profits > 0 else 0.0
        return profits / losses

    @staticmethod
    def average_win_loss_ratio(returns: np.ndarray) -> float:
        """Average winning return / average absolute losing return. Returns 0 if no losses."""
        returns = np.asarray(returns, dtype=float)
        wins = returns[returns > 0]
        losses = returns[returns < 0]
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(abs(losses.mean())) if len(losses) > 0 else 0.0
        if avg_loss < 1e-10:
            return 0.0
        return avg_win / avg_loss

    @staticmethod
    def value_at_risk(
        returns: np.ndarray, confidence_level: float = 0.95
    ) -> float:
        """Historical VaR at given confidence level (negative decimal)."""
        returns = np.asarray(returns, dtype=float)
        if len(returns) == 0:
            return 0.0
        return float(np.percentile(returns, (1 - confidence_level) * 100))

    @staticmethod
    def conditional_var(
        returns: np.ndarray, confidence_level: float = 0.95
    ) -> float:
        """Expected Shortfall / CVaR (mean of returns below VaR threshold)."""
        returns = np.asarray(returns, dtype=float)
        if len(returns) == 0:
            return 0.0
        var = TradingMetrics.value_at_risk(returns, confidence_level)
        tail = returns[returns <= var]
        return float(tail.mean()) if len(tail) > 0 else var

    # ------------------------------------------------------------------
    # Aggregate method
    # ------------------------------------------------------------------

    @staticmethod
    def all_metrics(
        returns: np.ndarray, periods_per_year: int = 252
    ) -> Dict[str, float]:
        """
        Compute all trading metrics in one call.

        Percentages (cumulative_return, annualized_return, max_drawdown,
        value_at_risk_95, conditional_var_95) are returned as % values
        (e.g. 25.0 means 25 %).  win_rate is already 0–100.
        Ratios (sharpe, sortino, calmar, profit_factor, avg_win_loss_ratio)
        are returned as plain numbers.

        All values are guaranteed finite (inf/nan → 0.0).
        """
        returns = np.asarray(returns, dtype=float)

        if len(returns) == 0:
            return {
                "cumulative_return": 0.0,
                "annualized_return": 0.0,
                "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0,
                "max_drawdown": 0.0,
                "calmar_ratio": 0.0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "avg_win_loss_ratio": 0.0,
                "value_at_risk_95": 0.0,
                "conditional_var_95": 0.0,
            }

        raw = {
            "cumulative_return":  TradingMetrics.cumulative_return(returns) * 100.0,
            "annualized_return":  TradingMetrics.annualized_return(returns, periods_per_year) * 100.0,
            "sharpe_ratio":       TradingMetrics.sharpe_ratio(returns, periods_per_year=periods_per_year),
            "sortino_ratio":      TradingMetrics.sortino_ratio(returns, periods_per_year=periods_per_year),
            "max_drawdown":       TradingMetrics.max_drawdown(returns) * 100.0,
            "calmar_ratio":       TradingMetrics.calmar_ratio(returns, periods_per_year),
            "win_rate":           TradingMetrics.win_rate(returns),
            "profit_factor":      TradingMetrics.profit_factor(returns),
            "avg_win_loss_ratio": TradingMetrics.average_win_loss_ratio(returns),
            "value_at_risk_95":   TradingMetrics.value_at_risk(returns, 0.95) * 100.0,
            "conditional_var_95": TradingMetrics.conditional_var(returns, 0.95) * 100.0,
        }

        # Safety net: replace any remaining inf/nan with 0.0
        return {k: float(v) if np.isfinite(v) else 0.0 for k, v in raw.items()}