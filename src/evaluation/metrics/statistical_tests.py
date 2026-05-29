"""
Statistical tests for model comparison and significance testing
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class StatisticalTests:
    """Statistical tests for model evaluation"""
    
    @staticmethod
    def diebold_mariano_test(
        errors1: np.ndarray,
        errors2: np.ndarray,
        h: int = 1,
        loss_function: str = 'squared'
    ) -> Dict[str, float]:
        """
        Diebold-Mariano test for forecast comparison
        
        Args:
            errors1: Forecast errors from model 1
            errors2: Forecast errors from model 2
            h: Forecast horizon
            loss_function: 'squared', 'absolute', or 'squared_difference'
            
        Returns:
            Dictionary with test statistics and p-value
        """
        # Calculate loss differential
        if loss_function == 'squared':
            d = errors1**2 - errors2**2
        elif loss_function == 'absolute':
            d = np.abs(errors1) - np.abs(errors2)
        elif loss_function == 'squared_difference':
            d = (errors1 - errors2)**2
        else:
            raise ValueError(f"Unknown loss function: {loss_function}")
        
        # Calculate Diebold-Mariano statistic
        n = len(d)
        d_bar = np.mean(d)
        
        # Estimate variance using Newey-West estimator
        gamma = np.zeros(min(h, n))
        for lag in range(min(h, n)):
            if lag == 0:
                gamma[lag] = np.mean((d - d_bar)**2)
            else:
                gamma[lag] = np.mean((d[:-lag] - d_bar) * (d[lag:] - d_bar))
        
        # Weighted sum
        weights = 1 - np.arange(len(gamma)) / len(gamma)
        variance = gamma[0] + 2 * np.sum(weights[1:] * gamma[1:])
        
        # DM statistic
        dm_stat = d_bar / np.sqrt(variance / n)
        
        # p-value (two-tailed)
        p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
        
        return {
            'dm_statistic': dm_stat,
            'p_value': p_value,
            'model1_better': dm_stat < 0 and p_value < 0.05,
            'model2_better': dm_stat > 0 and p_value < 0.05
        }
    
    @staticmethod
    def residual_diagnostics(residuals: np.ndarray) -> Dict[str, Dict]:
        """
        Comprehensive residual diagnostics
        
        Args:
            residuals: Model residuals
            
        Returns:
            Dictionary with diagnostic results
        """
        diagnostics = {}
        
        # 1. Normality test (Jarque-Bera)
        jb_stat, jb_p_value = stats.jarque_bera(residuals)
        diagnostics['jarque_bera'] = {
            'statistic': jb_stat,
            'p_value': jb_p_value,
            'normal': jb_p_value > 0.05
        }
        
        # 2. Mean test
        t_stat, t_p_value = stats.ttest_1samp(residuals, 0)
        diagnostics['zero_mean'] = {
            'statistic': t_stat,
            'p_value': t_p_value,
            'zero_mean': t_p_value > 0.05
        }
        
        # 3. Simple autocorrelation test (lag 1)
        if len(residuals) > 1:
            corr = np.corrcoef(residuals[:-1], residuals[1:])[0, 1]
            diagnostics['autocorrelation'] = {
                'lag1_correlation': corr,
                'no_correlation': abs(corr) < 0.1
            }
        
        return diagnostics
    
    @staticmethod
    def forecast_encompassing_test(
        errors1: np.ndarray,
        errors2: np.ndarray,
        h: int = 1
    ) -> Dict[str, float]:
        """
        Forecast encompassing test (Clements-Hendry)
        
        Args:
            errors1: Errors from model 1
            errors2: Errors from model 2
            h: Forecast horizon
            
        Returns:
            Test statistics
        """
        # Test if model 2 encompasses model 1
        d = errors1 - errors2
        e = errors1
        
        # Regression: d = beta * e + error
        slope, intercept, r_value, p_value, std_err = stats.linregress(e, d)
        
        return {
            'beta': slope,
            'p_value': p_value,
            'model1_encompassed': abs(slope) < 1e-6 or p_value > 0.05,
            'model2_encompassed': abs(slope) > 1 - 1e-6 and p_value < 0.05
        }
    
    @staticmethod
    def paired_t_test(
        predictions1: np.ndarray,
        predictions2: np.ndarray,
        actual: np.ndarray
    ) -> Dict[str, float]:
        """
        Paired t-test for comparing two models
        
        Args:
            predictions1: Predictions from model 1
            predictions2: Predictions from model 2
            actual: Actual values
            
        Returns:
            Test results
        """
        errors1 = actual - predictions1
        errors2 = actual - predictions2
        diff = errors1 - errors2
        
        t_stat, p_value = stats.ttest_rel(errors1, errors2)
        
        return {
            't_statistic': t_stat,
            'p_value': p_value,
            'significant_difference': p_value < 0.05,
            'mean_diff': np.mean(diff),
            'std_diff': np.std(diff)
        }
    
    @staticmethod
    def sign_test(
        predictions1: np.ndarray,
        predictions2: np.ndarray,
        actual: np.ndarray
    ) -> Dict[str, float]:
        """
        Sign test for comparing directional accuracy
        
        Args:
            predictions1: Predictions from model 1
            predictions2: Predictions from model 2
            actual: Actual values
            
        Returns:
            Test results
        """
        # Calculate directional accuracy for each model
        actual_direction = np.sign(np.diff(actual))
        pred1_direction = np.sign(np.diff(predictions1))
        pred2_direction = np.sign(np.diff(predictions2))
        
        # Align lengths
        min_len = min(len(actual_direction), len(pred1_direction), len(pred2_direction))
        actual_direction = actual_direction[:min_len]
        pred1_direction = pred1_direction[:min_len]
        pred2_direction = pred2_direction[:min_len]
        
        # Count correct predictions
        correct1 = (actual_direction == pred1_direction).sum()
        correct2 = (actual_direction == pred2_direction).sum()
        
        # Binomial test
        n = min_len
        k = (correct1 > correct2).sum()
        
        p_value = stats.binom_test(k, n, 0.5)
        
        return {
            'model1_correct': correct1,
            'model2_correct': correct2,
            'n_observations': n,
            'p_value': p_value,
            'significant_difference': p_value < 0.05
        }
