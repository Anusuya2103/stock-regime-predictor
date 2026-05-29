"""
Data splitting utilities for time series
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, List, Optional
from sklearn.model_selection import TimeSeriesSplit
from loguru import logger

class TimeSeriesDataSplitter:
    """Time series data splitting with expanding window validation"""
    
    def __init__(self, train_ratio: float = 0.7, val_ratio: float = 0.15, test_ratio: float = 0.15):
        """
        Initialize splitter
        
        Args:
            train_ratio: Ratio of data for training
            val_ratio: Ratio of data for validation
            test_ratio: Ratio of data for testing
        """
        assert train_ratio + val_ratio + test_ratio == 1.0, "Ratios must sum to 1"
        
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
    
    def split_by_date(
        self,
        df: pd.DataFrame,
        date_column: str = 'date'
    ) -> Dict[str, pd.DataFrame]:
        """
        Split data chronologically
        
        Args:
            df: DataFrame with time series data
            date_column: Column containing dates
            
        Returns:
            Dictionary with train, validation, test splits
        """
        # Ensure data is sorted by date
        df = df.sort_values(date_column).reset_index(drop=True)
        
        n = len(df)
        train_end = int(n * self.train_ratio)
        val_end = train_end + int(n * self.val_ratio)
        
        train_data = df.iloc[:train_end]
        val_data = df.iloc[train_end:val_end]
        test_data = df.iloc[val_end:]
        
        logger.info(f"Split data: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")
        
        return {
            'train': train_data,
            'validation': val_data,
            'test': test_data
        }
