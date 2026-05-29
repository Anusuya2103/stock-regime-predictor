"""
Visualization tools for regime analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from typing import Dict, List, Optional, Tuple
from loguru import logger

class RegimeVisualizer:
    """
    Create visualizations for regime analysis
    """
    
    def __init__(self, regime_detector):
        """
        Initialize regime visualizer
        
        Args:
            regime_detector: Fitted HMMRegimeDetector instance
        """
        self.detector = regime_detector
        self.regime_names = regime_detector.regime_names if regime_detector.regime_names else {}
        self.regime_colors = {
            'Low_Volatility': '#2ecc71',   # Green
            'Medium_Volatility': '#f39c12', # Orange
            'High_Volatility': '#e74c3c'    # Red
        }
    
    def plot_regime_timeline(
        self,
        df: pd.DataFrame,
        labels: np.ndarray,
        figsize: Tuple[int, int] = (15, 8)
    ) -> plt.Figure:
        """
        Plot regime timeline with price overlay
        
        Args:
            df: DataFrame with price data
            labels: Regime labels
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        # Get dates
        if 'date' in df.columns:
            dates = pd.to_datetime(df['date'])
        elif df.index.name == 'date' or isinstance(df.index, pd.DatetimeIndex):
            dates = df.index
        else:
            dates = range(len(df))
        
        # Plot price
        if 'close' in df.columns:
            ax.plot(dates, df['close'].values, 'k-', linewidth=1, label='Close Price')
        else:
            # Use first numeric column as price
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                ax.plot(dates, df[numeric_cols[0]].values, 'k-', linewidth=1, label='Price')
        
        # Add colored background for regimes
        unique_regimes = np.unique(labels)
        for regime in unique_regimes:
            regime_mask = labels == regime
            regime_name = self.regime_names.get(regime, f'Regime_{regime}')
            color = self.regime_colors.get(regime_name, 'gray')
            
            # Find contiguous blocks
            regime_indices = np.where(regime_mask)[0]
            if len(regime_indices) > 0:
                # Group contiguous indices
                splits = np.split(regime_indices, np.where(np.diff(regime_indices) != 1)[0] + 1)
                for split in splits:
                    if len(split) > 0:
                        start = dates[split[0]] if hasattr(dates, '__getitem__') else dates[split[0]]
                        end = dates[split[-1]] if hasattr(dates, '__getitem__') else dates[split[-1]]
                        ax.axvspan(start, end, alpha=0.3, color=color)
        
        ax.set_title('Market Regimes with Price Overlay', fontsize=14, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Price', fontsize=12)
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        return fig
    
    def plot_regime_transition_matrix(
        self,
        labels: np.ndarray,
        figsize: Tuple[int, int] = (8, 6)
    ) -> plt.Figure:
        """
        Plot regime transition matrix
        
        Args:
            labels: Regime labels
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        # Calculate transition matrix
        n_regimes = self.detector.n_regimes
        trans_matrix = np.zeros((n_regimes, n_regimes))
        
        for i in range(len(labels) - 1):
            trans_matrix[labels[i], labels[i+1]] += 1
        
        # Normalize
        row_sums = trans_matrix.sum(axis=1, keepdims=True)
        trans_matrix = np.divide(trans_matrix, row_sums, where=row_sums != 0)
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=figsize)
        
        im = ax.imshow(trans_matrix, cmap='YlOrRd', aspect='auto')
        
        # Add text annotations
        for i in range(n_regimes):
            for j in range(n_regimes):
                text = ax.text(j, i, f'{trans_matrix[i, j]:.2f}',
                             ha="center", va="center", color="black" if trans_matrix[i, j] < 0.5 else "white")
        
        ax.set_xticks(range(n_regimes))
        ax.set_yticks(range(n_regimes))
        ax.set_xticklabels([self.regime_names.get(i, f'Regime_{i}') for i in range(n_regimes)], rotation=45)
        ax.set_yticklabels([self.regime_names.get(i, f'Regime_{i}') for i in range(n_regimes)])
        
        ax.set_title('Regime Transition Matrix', fontsize=14, fontweight='bold')
        ax.set_xlabel('To Regime', fontsize=12)
        ax.set_ylabel('From Regime', fontsize=12)
        
        plt.colorbar(im, ax=ax, label='Transition Probability')
        plt.tight_layout()
        
        return fig
    
    def plot_regime_heatmap(
        self,
        labels: np.ndarray,
        window_size: int = 30,
        figsize: Tuple[int, int] = (12, 6)
    ) -> plt.Figure:
        """
        Create heatmap of regime frequencies over time
        
        Args:
            labels: Regime labels
            window_size: Rolling window size for transition frequency
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        # Create rolling window regime frequencies
        rolling_freq = []
        
        for i in range(len(labels) - window_size + 1):
            window_labels = labels[i:i+window_size]
            freq = np.bincount(window_labels, minlength=self.detector.n_regimes)
            rolling_freq.append(freq / window_size)
        
        rolling_freq = np.array(rolling_freq)
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=figsize)
        
        im = ax.imshow(rolling_freq.T, aspect='auto', cmap='RdYlGn', 
                       extent=[0, len(rolling_freq), -0.5, self.detector.n_regimes - 0.5])
        
        ax.set_yticks(range(self.detector.n_regimes))
        ax.set_yticklabels([self.regime_names.get(i, f'Regime_{i}') 
                           for i in range(self.detector.n_regimes)])
        ax.set_xlabel('Time Window', fontsize=12)
        ax.set_ylabel('Regime', fontsize=12)
        ax.set_title(f'Regime Distribution Over Time (Rolling {window_size}-day Windows)', 
                    fontsize=14, fontweight='bold')
        
        plt.colorbar(im, ax=ax, label='Frequency')
        
        return fig
