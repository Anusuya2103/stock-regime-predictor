"""Data cleaning utilities."""

import pandas as pd
import numpy as np
from typing import List, Optional, Tuple
from loguru import logger


class DataCleaner:
    """Clean and preprocess financial data."""
    
    @staticmethod
    def handle_missing_values(
        df: pd.DataFrame,
        strategy: str = 'forward_fill',
        limit: int = 5
    ) -> pd.DataFrame:
        """Handle missing values in the dataset.
        
        Args:
            df: Input DataFrame
            strategy: Strategy for handling missing values 
                     (forward_fill, backward_fill, interpolate, drop)
            limit: Maximum number of consecutive NaNs to fill
            
        Returns:
            Cleaned DataFrame
        """
        df = df.copy()
        
        missing_before = df.isnull().sum().sum()
        
        if strategy == 'forward_fill':
            df = df.fillna(method='ffill', limit=limit)
        elif strategy == 'backward_fill':
            df = df.fillna(method='bfill', limit=limit)
        elif strategy == 'interpolate':
            df = df.interpolate(method='linear', limit=limit)
        elif strategy == 'drop':
            df = df.dropna()
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        missing_after = df.isnull().sum().sum()
        
        logger.info(f"Filled {missing_before - missing_after} missing values using {strategy}")
        
        return df
    
    @staticmethod
    def remove_outliers(
        df: pd.DataFrame,
        columns: List[str] = None,
        method: str = 'zscore',
        threshold: float = 3.0
    ) -> pd.DataFrame:
        """Remove or cap outliers.
        
        Args:
            df: Input DataFrame
            columns: Columns to check for outliers (None = all numeric)
            method: Method for outlier detection (zscore, iqr)
            threshold: Threshold for outlier detection
            
        Returns:
            DataFrame with outliers handled
        """
        df = df.copy()
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        initial_len = len(df)
        
        for col in columns:
            if col in df.columns:
                if method == 'zscore':
                    z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                    df = df[z_scores < threshold]
                elif method == 'iqr':
                    q1 = df[col].quantile(0.25)
                    q3 = df[col].quantile(0.75)
                    iqr = q3 - q1
                    lower = q1 - threshold * iqr
                    upper = q3 + threshold * iqr
                    df = df[(df[col] >= lower) & (df[col] <= upper)]
        
        logger.info(f"Removed {initial_len - len(df)} rows with outliers")
        
        return df
    
    @staticmethod
    def cap_outliers(
        df: pd.DataFrame,
        columns: List[str] = None,
        method: str = 'zscore',
        threshold: float = 3.0
    ) -> pd.DataFrame:
        """Cap outliers instead of removing them.
        
        Args:
            df: Input DataFrame
            columns: Columns to cap
            method: Method for outlier detection
            threshold: Threshold
            
        Returns:
            DataFrame with capped outliers
        """
        df = df.copy()
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        for col in columns:
            if col in df.columns:
                if method == 'zscore':
                    mean = df[col].mean()
                    std = df[col].std()
                    df[col] = np.clip(
                        df[col],
                        mean - threshold * std,
                        mean + threshold * std
                    )
                elif method == 'iqr':
                    q1 = df[col].quantile(0.25)
                    q3 = df[col].quantile(0.75)
                    iqr = q3 - q1
                    lower = q1 - threshold * iqr
                    upper = q3 + threshold * iqr
                    df[col] = np.clip(df[col], lower, upper)
        
        return df
    
    @staticmethod
    def remove_duplicates(
        df: pd.DataFrame,
        subset: List[str] = None,
        keep: str = 'first'
    ) -> pd.DataFrame:
        """Remove duplicate rows.
        
        Args:
            df: Input DataFrame
            subset: Columns to consider for duplicates
            keep: Which duplicate to keep (first, last, False)
            
        Returns:
            DataFrame without duplicates
        """
        initial_len = len(df)
        df = df.drop_duplicates(subset=subset, keep=keep)
        
        logger.info(f"Removed {initial_len - len(df)} duplicate rows")
        
        return df
    
    @staticmethod
    def validate_data_types(
        df: pd.DataFrame,
        type_map: dict = None
    ) -> pd.DataFrame:
        """Validate and convert data types.
        
        Args:
            df: Input DataFrame
            type_map: Dictionary mapping column names to types
            
        Returns:
            DataFrame with corrected types
        """
        if type_map is None:
            # Default type map for financial data
            type_map = {
                'date': 'datetime64[ns]',
                'open': 'float64',
                'high': 'float64',
                'low': 'float64',
                'close': 'float64',
                'volume': 'float64'
            }
        
        for col, dtype in type_map.items():
            if col in df.columns:
                try:
                    if dtype == 'datetime64[ns]':
                        df[col] = pd.to_datetime(df[col])
                    else:
                        df[col] = df[col].astype(dtype)
                except Exception as e:
                    logger.warning(f"Could not convert {col} to {dtype}: {e}")
        
        return df
    
    @staticmethod
    def clean_price_data(df: pd.DataFrame) -> pd.DataFrame:
        """Clean price data specifically.
        
        Args:
            df: Input DataFrame with OHLC data
            
        Returns:
            Cleaned DataFrame
        """
        df = df.copy()
        
        # Ensure high >= low
        invalid = df['high'] < df['low']
        if invalid.any():
            logger.warning(f"Found {invalid.sum()} rows where high < low, fixing...")
            df.loc[invalid, 'high'] = df.loc[invalid, 'low']
        
        # Ensure close is between high and low
        below_low = df['close'] < df['low']
        above_high = df['close'] > df['high']
        
        if below_low.any() or above_high.any():
            logger.warning("Found close values outside high-low range, fixing...")
            df.loc[below_low, 'close'] = df.loc[below_low, 'low']
            df.loc[above_high, 'close'] = df.loc[above_high, 'high']
        
        # Remove zero or negative prices
        invalid_prices = (df['close'] <= 0) | (df['open'] <= 0)
        if invalid_prices.any():
            logger.warning(f"Removing {invalid_prices.sum()} rows with zero/negative prices")
            df = df[~invalid_prices]
        
        return df