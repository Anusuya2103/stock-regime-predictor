"""
Analyze and interpret market regimes
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from scipy import stats
from loguru import logger

class RegimeAnalyzer:
    """
    Analyze regime characteristics and transitions
    """
    
    def __init__(self, regime_detector):
        """
        Initialize regime analyzer
        
        Args:
            regime_detector: Fitted HMMRegimeDetector instance
        """
        self.detector = regime_detector
        self.regime_names = regime_detector.regime_names if regime_detector.regime_names else {}
        
    def calculate_regime_statistics(
        self,
        df: pd.DataFrame,
        labels: np.ndarray
    ) -> pd.DataFrame:
        """
        Calculate comprehensive statistics for each regime
        
        Args:
            df: DataFrame with market data
            labels: Regime labels
            
        Returns:
            DataFrame with regime statistics
        """
        stats_dict = {}
        
        for regime in range(self.detector.n_regimes):
            regime_mask = labels == regime
            regime_data = df[regime_mask]
            
            regime_stats = {
                'regime': regime,
                'name': self.regime_names.get(regime, f'Regime_{regime}'),
                'count': regime_mask.sum(),
                'percentage': (regime_mask.sum() / len(labels)) * 100,
            }
            
            # Add financial metrics
            if 'return' in regime_data.columns:
                returns = regime_data['return'].dropna()
                if len(returns) > 0:
                    regime_stats['avg_return'] = returns.mean() * 100
                    regime_stats['std_return'] = returns.std() * 100
                    regime_stats['sharpe_ratio'] = returns.mean() / returns.std() if returns.std() > 0 else 0
                    regime_stats['max_return'] = returns.max() * 100
                    regime_stats['min_return'] = returns.min() * 100
            
            # Add volatility metrics
            if 'volatility' in regime_data.columns:
                regime_stats['avg_volatility'] = regime_data['volatility'].mean() * 100
            
            # Add volume metrics
            if 'volume_ratio' in regime_data.columns:
                regime_stats['avg_volume_ratio'] = regime_data['volume_ratio'].mean()
            
            stats_dict[regime] = regime_stats
        
        return pd.DataFrame(stats_dict).T
    
    def analyze_regime_transitions(
        self,
        labels: np.ndarray,
        dates: pd.Series
    ) -> pd.DataFrame:
        """
        Analyze regime transitions over time
        
        Args:
            labels: Regime labels
            dates: Corresponding dates
            
        Returns:
            DataFrame with transition analysis
        """
        transitions = []
        
        # Convert dates to list if needed
        if hasattr(dates, 'iloc'):
            date_list = dates
        else:
            date_list = dates
        
        for i in range(1, len(labels)):
            if labels[i] != labels[i-1]:
                try:
                    date_val = date_list.iloc[i] if hasattr(date_list, 'iloc') else date_list[i]
                    # Convert to string if it's a datetime object
                    if hasattr(date_val, 'strftime'):
                        date_str = date_val.strftime('%Y-%m-%d')
                    else:
                        date_str = str(date_val)
                except:
                    date_str = str(i)
                
                transitions.append({
                    'date': date_str,
                    'from_regime': int(labels[i-1]),
                    'from_name': self.regime_names.get(labels[i-1], f'Regime_{labels[i-1]}'),
                    'to_regime': int(labels[i]),
                    'to_name': self.regime_names.get(labels[i], f'Regime_{labels[i]}')
                })
        
        transitions_df = pd.DataFrame(transitions)
        
        if not transitions_df.empty:
            logger.info(f"Found {len(transitions_df)} regime transitions")
        
        return transitions_df
    
    def calculate_regime_returns(
        self,
        df: pd.DataFrame,
        labels: np.ndarray,
        forward_days: int = 1
    ) -> pd.DataFrame:
        """
        Calculate forward returns for each regime
        
        Args:
            df: DataFrame with price data
            labels: Regime labels
            forward_days: Number of days forward to calculate returns
            
        Returns:
            DataFrame with regime-conditional returns
        """
        # Calculate forward returns
        df = df.copy()
        df['forward_return'] = df['close'].shift(-forward_days) / df['close'] - 1
        df['regime'] = labels
        
        # Drop NaN values
        df = df.dropna(subset=['forward_return'])
        
        # Calculate statistics per regime
        regime_returns = []
        
        for regime in range(self.detector.n_regimes):
            regime_df = df[df['regime'] == regime]
            
            if len(regime_df) > 0:
                regime_returns.append({
                    'regime': regime,
                    'name': self.regime_names.get(regime, f'Regime_{regime}'),
                    'count': len(regime_df),
                    'avg_return': regime_df['forward_return'].mean() * 100,
                    'std_return': regime_df['forward_return'].std() * 100,
                    'positive_ratio': (regime_df['forward_return'] > 0).mean() * 100,
                })
        
        return pd.DataFrame(regime_returns)
    
    def test_regime_differences(
        self,
        df: pd.DataFrame,
        labels: np.ndarray,
        metric: str = 'return'
    ) -> Dict[str, any]:
        """
        Test if regimes are statistically different
        
        Args:
            df: DataFrame with data
            labels: Regime labels
            metric: Metric to test
            
        Returns:
            Dictionary with test results
        """
        if metric not in df.columns:
            return {'error': f"Metric {metric} not found in dataframe"}
        
        # Collect data for each regime
        regime_data = []
        for regime in range(self.detector.n_regimes):
            regime_mask = labels == regime
            regime_values = df[regime_mask][metric].dropna().values
            regime_data.append(regime_values)
        
        # Perform ANOVA test
        valid_data = [d for d in regime_data if len(d) > 1]
        if len(valid_data) < 2:
            return {'error': 'Not enough data for statistical test'}
        
        f_stat, p_value = stats.f_oneway(*valid_data)
        
        return {
            'anova_f_statistic': f_stat,
            'anova_p_value': p_value,
            'regimes_significantly_different': p_value < 0.05
        }
    
    def get_regime_forecast_signals(
        self,
        proba: np.ndarray,
        threshold: float = 0.6
    ) -> pd.DataFrame:
        """
        Generate trading signals based on regime probabilities
        
        Args:
            proba: Regime probabilities from HMM
            threshold: Probability threshold for signal generation
            
        Returns:
            DataFrame with trading signals
        """
        signals = []
        
        for t, probs in enumerate(proba):
            # Find regime with highest probability
            current_regime = np.argmax(probs)
            confidence = probs[current_regime]
            
            # Generate signals based on regime
            if current_regime == 0 and confidence > threshold:  # Low volatility
                signal = 'LONG'
                strength = confidence
            elif current_regime == 2 and confidence > threshold:  # High volatility
                signal = 'SHORT'
                strength = confidence
            else:
                signal = 'NEUTRAL'
                strength = confidence
            
            signals.append({
                'time': t,
                'regime': int(current_regime),
                'regime_name': self.regime_names.get(current_regime, f'Regime_{current_regime}'),
                'confidence': float(confidence),
                'signal': signal,
                'signal_strength': float(strength)
            })
        
        return pd.DataFrame(signals)
