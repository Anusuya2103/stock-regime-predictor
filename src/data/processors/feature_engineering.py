"""Feature engineering for financial data."""

import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Any
from loguru import logger


class FeatureEngineer:
    """Engineer features from raw financial data."""
    
    def __init__(self):
        """Initialize feature engineer."""
        pass
    
    def create_lag_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        lags: List[int] = None
    ) -> pd.DataFrame:
        """Create lagged features.
        
        Args:
            df: Input DataFrame
            columns: Columns to create lags for
            lags: List of lag periods (default: [1, 2, 3, 5, 10, 20])
            
        Returns:
            DataFrame with lag features
        """
        if lags is None:
            lags = [1, 2, 3, 5, 10, 20]
        
        df = df.copy()
        
        for col in columns:
            if col in df.columns:
                for lag in lags:
                    df[f'{col}_lag_{lag}'] = df[col].shift(lag)
        
        return df
    
    def create_rolling_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        windows: List[int] = None
    ) -> pd.DataFrame:
        """Create rolling window features.
        
        Args:
            df: Input DataFrame
            columns: Columns to create rolling features for
            windows: List of window sizes (default: [5, 10, 20, 50])
            
        Returns:
            DataFrame with rolling features
        """
        if windows is None:
            windows = [5, 10, 20, 50]
        
        df = df.copy()
        
        for col in columns:
            if col in df.columns:
                for window in windows:
                    # Rolling mean
                    df[f'{col}_rolling_mean_{window}'] = df[col].rolling(window).mean()
                    # Rolling std
                    df[f'{col}_rolling_std_{window}'] = df[col].rolling(window).std()
                    # Rolling min/max
                    df[f'{col}_rolling_min_{window}'] = df[col].rolling(window).min()
                    df[f'{col}_rolling_max_{window}'] = df[col].rolling(window).max()
        
        return df
    
    def create_interaction_features(
        self,
        df: pd.DataFrame,
        feature_pairs: List[tuple] = None
    ) -> pd.DataFrame:
        """Create interaction features between feature pairs.
        
        Args:
            df: Input DataFrame
            feature_pairs: List of (col1, col2) tuples
            
        Returns:
            DataFrame with interaction features
        """
        if feature_pairs is None:
            # Default common interactions
            feature_pairs = [
                ('return', 'volume'),
                ('rsi', 'volatility'),
                ('macd', 'atr'),
                ('price', 'volume')
            ]
        
        df = df.copy()
        
        for col1, col2 in feature_pairs:
            if col1 in df.columns and col2 in df.columns:
                # Ratio
                df[f'{col1}_div_{col2}'] = df[col1] / (df[col2] + 1e-8)
                # Product
                df[f'{col1}_mult_{col2}'] = df[col1] * df[col2]
        
        return df
    
    def add_time_features(self, df: pd.DataFrame, date_column: str = 'date') -> pd.DataFrame:
        """Add time-based features.
        
        Args:
            df: Input DataFrame
            date_column: Name of date column
            
        Returns:
            DataFrame with time features
        """
        df = df.copy()
        
        if date_column in df.columns:
            df[date_column] = pd.to_datetime(df[date_column])
            
            # Extract time components
            df['day_of_week'] = df[date_column].dt.dayofweek
            df['day_of_month'] = df[date_column].dt.day
            df['month'] = df[date_column].dt.month
            df['quarter'] = df[date_column].dt.quarter
            df['year'] = df[date_column].dt.year
            df['is_month_start'] = df[date_column].dt.is_month_start.astype(int)
            df['is_month_end'] = df[date_column].dt.is_month_end.astype(int)
            
            # Cyclical encoding for day of week
            df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
            df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
            
            # Cyclical encoding for month
            df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
            df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        return df
    
    def add_target_features(
        self,
        df: pd.DataFrame,
        target_column: str = 'close',
        horizons: List[int] = None
    ) -> pd.DataFrame:
        """Add target variable features (future returns).
        
        Args:
            df: Input DataFrame
            target_column: Column to use for target
            horizons: List of forecast horizons
            
        Returns:
            DataFrame with target features
        """
        if horizons is None:
            horizons = [1, 5, 10, 20]
        
        df = df.copy()
        
        if target_column in df.columns:
            # Future returns (for prediction)
            for h in horizons:
                df[f'target_return_{h}'] = df[target_column].shift(-h) / df[target_column] - 1
            
            # Price change
            df['target_price_change'] = df[target_column].shift(-1) - df[target_column]
            
            # Direction (binary classification target)
            df['target_direction'] = (df[target_column].shift(-1) > df[target_column]).astype(int)
        
        return df
    
    def engineer_all_features(
        self,
        df: pd.DataFrame,
        target_column: str = 'close',
        selected_indicators: List[str] = None
    ) -> pd.DataFrame:
        """Apply all feature engineering steps.
        
        Args:
            df: Input DataFrame
            target_column: Target column name
            selected_indicators: List of indicators to use
            
        Returns:
            DataFrame with all engineered features
        """
        logger.info("Engineering features...")
        
        df = df.copy()
        
        # Get numeric columns for feature creation
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = ['date', 'ticker', 'target_return_1', 'target_price_change', 
                        'target_direction', 'day_of_week', 'month', 'year']
        feature_cols = [c for c in numeric_cols if c not in exclude_cols]
        
        # Create lag features
        df = self.create_lag_features(df, feature_cols, [1, 2, 3, 5, 10])
        
        # Create rolling features
        df = self.create_rolling_features(df, ['return', 'volume', 'close'], [5, 10, 20])
        
        # Add time features
        df = self.add_time_features(df)
        
        # Add target features
        df = self.add_target_features(df, target_column)
        
        logger.info(f"Created {len(df.columns)} total features")
        
        return df