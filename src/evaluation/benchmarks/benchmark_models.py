"""
Implementation of benchmark models for comparison
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Optional heavy dependencies — imported lazily so missing installs
# don't prevent the rest of the codebase from loading.
try:
    from arch import arch_model as _arch_model
    _ARCH_AVAILABLE = True
except ImportError:
    _arch_model = None
    _ARCH_AVAILABLE = False

try:
    from statsmodels.tsa.arima.model import ARIMA as _ARIMA
    _STATSMODELS_AVAILABLE = True
except ImportError:
    _ARIMA = None
    _STATSMODELS_AVAILABLE = False

class BenchmarkModels:
    """Collection of benchmark models for comparison"""
    
    @staticmethod
    def arima_model(
        y_train: np.ndarray,
        y_test: np.ndarray,
        order: Tuple[int, int, int] = (5, 1, 0)
    ) -> np.ndarray:
        """ARIMA model"""
        if not _STATSMODELS_AVAILABLE:
            print("statsmodels not installed — returning historical mean fallback.")
            return np.full(len(y_test), np.mean(y_train))
        try:
            model = _ARIMA(y_train, order=order)
            fitted = model.fit()
            predictions = fitted.forecast(len(y_test))
            return predictions
        except Exception as e:
            print(f"ARIMA failed: {e}")
            return np.full(len(y_test), np.mean(y_train))
    
    @staticmethod
    def garch_model(
        y_train: np.ndarray,
        y_test: np.ndarray,
        p: int = 1,
        q: int = 1
    ) -> np.ndarray:
        """GARCH(1,1) volatility model"""
        if not _ARCH_AVAILABLE:
            print("arch not installed — returning historical std fallback.")
            return np.full(len(y_test), np.std(y_train))
        try:
            model = _arch_model(y_train * 100, vol='Garch', p=p, q=q)
            fitted = model.fit(disp='off')
            forecasts = fitted.forecast(horizon=len(y_test))
            volatility = np.sqrt(forecasts.variance.values[-1, :])
            return volatility / 100
        except Exception as e:
            print(f"GARCH failed: {e}")
            return np.full(len(y_test), np.std(y_train))
    
    @staticmethod
    def naive_forecast(y_train: np.ndarray, y_test: np.ndarray) -> np.ndarray:
        """Naive forecast (last value)"""
        return np.full(len(y_test), y_train[-1])
    
    @staticmethod
    def historical_mean(y_train: np.ndarray, y_test: np.ndarray) -> np.ndarray:
        """Historical mean forecast"""
        return np.full(len(y_test), np.mean(y_train))
    
    @staticmethod
    def random_forest(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        n_estimators: int = 100,
        max_depth: int = 10
    ) -> np.ndarray:
        """Random Forest"""
        try:
            # Flatten the sequences if 3D
            if len(X_train.shape) == 3:
                X_train = X_train.reshape(X_train.shape[0], -1)
                X_test = X_test.reshape(X_test.shape[0], -1)
            
            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42,
                n_jobs=-1
            )
            model.fit(X_train, y_train.flatten())
            predictions = model.predict(X_test)
            return predictions
        except Exception as e:
            print(f"Random Forest failed: {e}")
            return np.zeros(len(X_test))
    
    @staticmethod
    def gradient_boosting(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        n_estimators: int = 100,
        learning_rate: float = 0.1
    ) -> np.ndarray:
        """Gradient Boosting"""
        try:
            # Flatten the sequences if 3D
            if len(X_train.shape) == 3:
                X_train = X_train.reshape(X_train.shape[0], -1)
                X_test = X_test.reshape(X_test.shape[0], -1)
            
            model = GradientBoostingRegressor(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                random_state=42
            )
            model.fit(X_train, y_train.flatten())
            predictions = model.predict(X_test)
            return predictions
        except Exception as e:
            print(f"Gradient Boosting failed: {e}")
            return np.zeros(len(X_test))
