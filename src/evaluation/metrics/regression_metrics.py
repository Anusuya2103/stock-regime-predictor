"""
Regression metrics for forecasting accuracy
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')


class RegressionMetrics:
    """Comprehensive regression metrics for forecasting"""
    
    @staticmethod
    def _flatten(arr):
        """Flatten array to 1D"""
        if isinstance(arr, np.ndarray):
            return arr.flatten()
        return arr
    
    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Root Mean Square Error"""
        y_true = RegressionMetrics._flatten(y_true)
        y_pred = RegressionMetrics._flatten(y_pred)
        return np.sqrt(mean_squared_error(y_true, y_pred))
    
    @staticmethod
    def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Absolute Error"""
        y_true = RegressionMetrics._flatten(y_true)
        y_pred = RegressionMetrics._flatten(y_pred)
        return mean_absolute_error(y_true, y_pred)
    
    @staticmethod
    def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Absolute Percentage Error"""
        y_true = RegressionMetrics._flatten(y_true)
        y_pred = RegressionMetrics._flatten(y_pred)
        
        # Avoid division by zero
        mask = y_true != 0
        if not mask.any():
            return np.inf
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    @staticmethod
    def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Symmetric Mean Absolute Percentage Error"""
        y_true = RegressionMetrics._flatten(y_true)
        y_pred = RegressionMetrics._flatten(y_pred)
        
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
        mask = denominator != 0
        if not mask.any():
            return np.inf
        return np.mean(np.abs(y_true[mask] - y_pred[mask]) / denominator[mask]) * 100
    
    @staticmethod
    def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Squared Error"""
        y_true = RegressionMetrics._flatten(y_true)
        y_pred = RegressionMetrics._flatten(y_pred)
        return mean_squared_error(y_true, y_pred)
    
    @staticmethod
    def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """R-squared score"""
        y_true = RegressionMetrics._flatten(y_true)
        y_pred = RegressionMetrics._flatten(y_pred)
        return r2_score(y_true, y_pred)
    
    @staticmethod
    def adjusted_r2(y_true: np.ndarray, y_pred: np.ndarray, n_features: int) -> float:
        """Adjusted R-squared"""
        y_true = RegressionMetrics._flatten(y_true)
        y_pred = RegressionMetrics._flatten(y_pred)
        r2 = RegressionMetrics.r2(y_true, y_pred)
        n = len(y_true)
        return 1 - (1 - r2) * (n - 1) / (n - n_features - 1)
    
    @staticmethod
    def mda(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Directional Accuracy"""
        y_true = RegressionMetrics._flatten(y_true)
        y_pred = RegressionMetrics._flatten(y_pred)
        
        true_direction = np.sign(np.diff(y_true))
        pred_direction = np.sign(np.diff(y_pred))
        
        # Align lengths
        min_len = min(len(true_direction), len(pred_direction))
        true_direction = true_direction[:min_len]
        pred_direction = pred_direction[:min_len]
        
        correct = (true_direction == pred_direction).sum()
        return correct / len(true_direction) * 100
    
    @staticmethod
    def theils_u(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Theil's U statistic (forecast accuracy)"""
        y_true = RegressionMetrics._flatten(y_true)
        y_pred = RegressionMetrics._flatten(y_pred)
        
        # Naive forecast (random walk)
        naive_errors = np.diff(y_true)
        model_errors = y_true[1:] - y_pred[1:]
        
        numerator = np.sqrt(np.mean(model_errors ** 2))
        denominator = np.sqrt(np.mean(naive_errors ** 2))
        
        return numerator / denominator if denominator > 0 else np.inf
    
    @staticmethod
    def qlik(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Qlik's loss function for volatility forecasting"""
        y_true = RegressionMetrics._flatten(y_true)
        y_pred = RegressionMetrics._flatten(y_pred)
        
        errors = y_true - y_pred
        return np.mean((y_true ** 2) * (errors ** 2))
    
    @staticmethod
    def all_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_features: int = None) -> Dict[str, float]:
        """Calculate all regression metrics"""
        y_true = RegressionMetrics._flatten(y_true)
        y_pred = RegressionMetrics._flatten(y_pred)
        
        metrics = {
            'rmse': RegressionMetrics.rmse(y_true, y_pred),
            'mae': RegressionMetrics.mae(y_true, y_pred),
            'mape': RegressionMetrics.mape(y_true, y_pred),
            'smape': RegressionMetrics.smape(y_true, y_pred),
            'mse': RegressionMetrics.mse(y_true, y_pred),
            'r2': RegressionMetrics.r2(y_true, y_pred),
            'mda': RegressionMetrics.mda(y_true, y_pred),
            'theils_u': RegressionMetrics.theils_u(y_true, y_pred)
        }
        
        if n_features is not None:
            metrics['adjusted_r2'] = RegressionMetrics.adjusted_r2(y_true, y_pred, n_features)
        
        return metrics