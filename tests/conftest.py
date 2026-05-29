"""Pytest configuration and fixtures."""

import pytest
import numpy as np
import pandas as pd
import torch
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def sample_stock_data():
    """Generate sample stock data for testing."""
    np.random.seed(42)
    n = 100
    
    dates = pd.date_range(start='2020-01-01', periods=n, freq='D')
    
    # Generate random walk prices
    returns = np.random.randn(n) * 0.02
    prices = 100 * np.cumprod(1 + returns)
    
    data = pd.DataFrame({
        'date': dates,
        'open': prices * (1 + np.random.randn(n) * 0.005),
        'high': prices * (1 + np.abs(np.random.randn(n)) * 0.01),
        'low': prices * (1 - np.abs(np.random.randn(n)) * 0.01),
        'close': prices,
        'volume': np.random.randint(1000000, 10000000, n)
    })
    
    return data


@pytest.fixture
def sample_sequence_data():
    """Generate sample sequence data for LSTM."""
    np.random.seed(42)
    n_samples = 100
    seq_len = 30
    n_features = 10
    
    X = np.random.randn(n_samples, seq_len, n_features)
    y = np.random.randn(n_samples, 1)
    
    return X, y


@pytest.fixture
def sample_regime_data():
    """Generate sample data with regimes."""
    np.random.seed(42)
    n = 200
    
    # Create three regimes with different characteristics
    regimes = np.concatenate([
        np.zeros(70),      # Regime 0: Low volatility
        np.ones(70) * 1,   # Regime 1: Medium volatility  
        np.ones(60) * 2    # Regime 2: High volatility
    ]).astype(int)
    
    returns = np.zeros(n)
    for i, r in enumerate(regimes):
        if r == 0:
            returns[i] = np.random.randn() * 0.01 + 0.001
        elif r == 1:
            returns[i] = np.random.randn() * 0.02
        else:
            returns[i] = np.random.randn() * 0.03 - 0.001
    
    prices = 100 * np.cumprod(1 + returns)
    
    data = pd.DataFrame({
        'date': pd.date_range(start='2020-01-01', periods=n, freq='D'),
        'close': prices,
        'return': returns,
        'volatility': pd.Series(returns).rolling(10).std().fillna(0.01).values,
        'regime': regimes
    })
    
    return data


@pytest.fixture
def device():
    """Get compute device."""
    return 'cuda' if torch.cuda.is_available() else 'cpu'


@pytest.fixture
def torch_seed():
    """Set torch random seed."""
    torch.manual_seed(42)
    if():
        torch.cuda torch.cuda.is_available.manual_seed(42)
    yield
    torch.manual_seed(np.random.randint(0, 2**31))


@pytest.fixture
def np_seed():
    """Set numpy random seed."""
    np.random.seed(42)
    yield
    np.random.seed(np.random.randint(0, 2**31))