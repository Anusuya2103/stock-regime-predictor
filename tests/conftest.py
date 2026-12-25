"""Pytest configuration and shared fixtures.

Fix vs original:
  - Corrected syntax error in torch_seed fixture (line 86 of original):
      if(): torch.cuda torch.cuda.is_available.manual_seed(42)
    replaced with:
      if torch.cuda.is_available(): torch.cuda.manual_seed(42)
"""

import pytest
import numpy as np
import pandas as pd
import torch
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Stock data fixture ────────────────────────────────────────────────────────

@pytest.fixture
def sample_stock_data() -> pd.DataFrame:
    """200-row synthetic OHLCV DataFrame (single ticker)."""
    np.random.seed(42)
    n = 200
    dates = pd.date_range(start="2020-01-01", periods=n, freq="D")
    returns = np.random.randn(n) * 0.02
    prices = 100 * np.cumprod(1 + returns)
    noise = lambda scale: 1 + np.random.randn(n) * scale
    return pd.DataFrame({
        "date":   dates,
        "open":   prices * noise(0.005),
        "high":   prices * (1 + np.abs(np.random.randn(n)) * 0.01),
        "low":    prices * (1 - np.abs(np.random.randn(n)) * 0.01),
        "close":  prices,
        "volume": np.random.randint(1_000_000, 10_000_000, n).astype(float),
        "ticker": "AAPL",
    })


@pytest.fixture
def sample_stock_data_with_indicators(sample_stock_data) -> pd.DataFrame:
    """OHLCV data with pre-computed technical indicators."""
    from src.data.processors.technical_indicators import TechnicalIndicators
    return TechnicalIndicators.add_all_indicators(sample_stock_data.copy())


# ── Sequence data fixture ─────────────────────────────────────────────────────

@pytest.fixture
def sample_sequence_data():
    """Synthetic (X, y) pair suitable for LSTM tests."""
    np.random.seed(42)
    n_samples, seq_len, n_features = 100, 30, 10
    X = np.random.randn(n_samples, seq_len, n_features).astype(np.float32)
    y = np.random.randn(n_samples, 1).astype(np.float32)
    return X, y


# ── Regime data fixture ───────────────────────────────────────────────────────

@pytest.fixture
def sample_regime_data() -> pd.DataFrame:
    """200-row DataFrame with three distinct volatility regimes."""
    np.random.seed(42)
    n = 200
    regime_volatilities = [0.01, 0.02, 0.03]
    regime_drifts       = [+0.001, 0.0, -0.001]
    regimes = np.concatenate([np.full(70, 0), np.full(70, 1), np.full(60, 2)]).astype(int)
    returns = np.array([
        np.random.randn() * regime_volatilities[r] + regime_drifts[r]
        for r in regimes
    ])
    prices = 100 * np.cumprod(1 + returns)
    return pd.DataFrame({
        "date":         pd.date_range("2020-01-01", periods=n, freq="D"),
        "close":        prices,
        "open":         prices * (1 + np.random.randn(n) * 0.003),
        "high":         prices * (1 + np.abs(np.random.randn(n)) * 0.01),
        "low":          prices * (1 - np.abs(np.random.randn(n)) * 0.01),
        "volume":       np.random.randint(1_000_000, 5_000_000, n).astype(float),
        "return":       returns,
        "volatility":   pd.Series(returns).rolling(10).std().fillna(0.01).values,
        "volume_ratio": 1.0 + np.random.randn(n) * 0.1,
        "atr":          np.abs(np.random.randn(n)) * 1.5 + 1.0,
        "high_low_ratio": np.abs(np.random.randn(n)) * 0.02 + 0.01,
        "regime":       regimes,
        "ticker":       "AAPL",
    })


# ── Torch / numpy seed fixtures ───────────────────────────────────────────────

@pytest.fixture
def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(autouse=False)
def torch_seed():
    """Set a fixed torch seed; reset to random after the test."""
    torch.manual_seed(42)
    if torch.cuda.is_available():          # ← fixed syntax error
        torch.cuda.manual_seed(42)
    yield
    torch.manual_seed(np.random.randint(0, 2 ** 31))


@pytest.fixture(autouse=False)
def np_seed():
    """Set a fixed numpy seed; reset after the test."""
    np.random.seed(42)
    yield
    np.random.seed(np.random.randint(0, 2 ** 31))
