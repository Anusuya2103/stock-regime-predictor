"""Data cleaning utilities for financial time series.

Changes vs original:
  - Replaced deprecated fillna(method='ffill'/'bfill') with ffill()/bfill()
    to support pandas >= 2.1.
  - Added explicit logging of fill strategy and counts.
  - Improved type hints throughout.
"""

import pandas as pd
import numpy as np
from typing import List, Optional
from loguru import logger


class DataCleaner:
    """Clean and preprocess financial time-series data."""

    # ------------------------------------------------------------------
    # Missing-value handling
    # ------------------------------------------------------------------

    @staticmethod
    def handle_missing_values(
        df: pd.DataFrame,
        strategy: str = "forward_fill",
        limit: int = 5,
    ) -> pd.DataFrame:
        """Handle missing values in the dataset.

        Args:
            df: Input DataFrame.
            strategy: One of 'forward_fill', 'backward_fill', 'interpolate',
                      or 'drop'.
            limit: Maximum number of consecutive NaNs to fill.

        Returns:
            Cleaned DataFrame.
        """
        df = df.copy()
        missing_before = int(df.isnull().sum().sum())

        if strategy == "forward_fill":
            df = df.ffill(limit=limit)          # pandas 2.x-compatible
        elif strategy == "backward_fill":
            df = df.bfill(limit=limit)          # pandas 2.x-compatible
        elif strategy == "interpolate":
            df = df.interpolate(method="linear", limit=limit)
        elif strategy == "drop":
            df = df.dropna()
        else:
            raise ValueError(
                f"Unknown strategy '{strategy}'. "
                "Choose from: forward_fill, backward_fill, interpolate, drop."
            )

        missing_after = int(df.isnull().sum().sum())
        logger.info(
            f"handle_missing_values({strategy}): "
            f"filled {missing_before - missing_after} of {missing_before} NaN cells."
        )
        return df

    # ------------------------------------------------------------------
    # Outlier handling
    # ------------------------------------------------------------------

    @staticmethod
    def remove_outliers(
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        method: str = "zscore",
        threshold: float = 3.0,
    ) -> pd.DataFrame:
        """Remove rows that contain outliers.

        For financial return series, prefer cap_outliers() so that extreme
        but legitimate moves are retained rather than dropped.

        Args:
            df: Input DataFrame.
            columns: Columns to check; defaults to all numeric columns.
            method: 'zscore' or 'iqr'.
            threshold: z-score threshold or IQR multiplier.

        Returns:
            DataFrame with outlier rows removed.
        """
        df = df.copy()
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        initial_len = len(df)
        for col in columns:
            if col not in df.columns:
                continue
            if method == "zscore":
                z = np.abs((df[col] - df[col].mean()) / df[col].std())
                df = df[z < threshold]
            elif method == "iqr":
                q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
                iqr = q3 - q1
                df = df[(df[col] >= q1 - threshold * iqr) & (df[col] <= q3 + threshold * iqr)]

        logger.info(f"remove_outliers: removed {initial_len - len(df)} rows.")
        return df

    @staticmethod
    def cap_outliers(
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        method: str = "zscore",
        threshold: float = 3.0,
    ) -> pd.DataFrame:
        """Cap (Winsorise) outliers rather than dropping them.

        Preferred for financial returns where extreme values carry real signal.

        Args:
            df: Input DataFrame.
            columns: Columns to cap; defaults to all numeric columns.
            method: 'zscore' or 'iqr'.
            threshold: z-score threshold or IQR multiplier.

        Returns:
            DataFrame with capped values.
        """
        df = df.copy()
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        for col in columns:
            if col not in df.columns:
                continue
            if method == "zscore":
                mean, std = df[col].mean(), df[col].std()
                df[col] = np.clip(df[col], mean - threshold * std, mean + threshold * std)
            elif method == "iqr":
                q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
                iqr = q3 - q1
                df[col] = np.clip(df[col], q1 - threshold * iqr, q3 + threshold * iqr)

        return df

    # ------------------------------------------------------------------
    # Duplicate handling
    # ------------------------------------------------------------------

    @staticmethod
    def remove_duplicates(
        df: pd.DataFrame,
        subset: Optional[List[str]] = None,
        keep: str = "first",
    ) -> pd.DataFrame:
        """Remove duplicate rows.

        Args:
            df: Input DataFrame.
            subset: Columns to consider for identifying duplicates.
            keep: 'first', 'last', or False.

        Returns:
            DataFrame without duplicates.
        """
        initial_len = len(df)
        df = df.drop_duplicates(subset=subset, keep=keep)
        logger.info(f"remove_duplicates: removed {initial_len - len(df)} rows.")
        return df

    # ------------------------------------------------------------------
    # Type validation
    # ------------------------------------------------------------------

    @staticmethod
    def validate_data_types(
        df: pd.DataFrame,
        type_map: Optional[dict] = None,
    ) -> pd.DataFrame:
        """Validate and convert column data types.

        Args:
            df: Input DataFrame.
            type_map: Mapping from column name to dtype string.
                      Defaults to standard OHLCV types.

        Returns:
            DataFrame with corrected types.
        """
        if type_map is None:
            type_map = {
                "date": "datetime64[ns]",
                "open": "float64",
                "high": "float64",
                "low": "float64",
                "close": "float64",
                "volume": "float64",
            }

        for col, dtype in type_map.items():
            if col not in df.columns:
                continue
            try:
                if dtype == "datetime64[ns]":
                    df[col] = pd.to_datetime(df[col])
                else:
                    df[col] = df[col].astype(dtype)
            except Exception as exc:
                logger.warning(f"Could not convert '{col}' to {dtype}: {exc}")

        return df

    # ------------------------------------------------------------------
    # Price-specific cleaning
    # ------------------------------------------------------------------

    @staticmethod
    def clean_price_data(df: pd.DataFrame) -> pd.DataFrame:
        """Clean OHLC price data for consistency.

        Checks performed:
          - high >= low
          - close between low and high
          - no zero or negative prices

        Args:
            df: DataFrame with open/high/low/close columns.

        Returns:
            Cleaned DataFrame.
        """
        df = df.copy()

        # Enforce high >= low
        invalid = df["high"] < df["low"]
        if invalid.any():
            logger.warning(f"clean_price_data: fixing {invalid.sum()} rows where high < low.")
            df.loc[invalid, "high"] = df.loc[invalid, "low"]

        # Enforce close within [low, high]
        below_low = df["close"] < df["low"]
        above_high = df["close"] > df["high"]
        if below_low.any():
            logger.warning(f"clean_price_data: clipping {below_low.sum()} close < low.")
            df.loc[below_low, "close"] = df.loc[below_low, "low"]
        if above_high.any():
            logger.warning(f"clean_price_data: clipping {above_high.sum()} close > high.")
            df.loc[above_high, "close"] = df.loc[above_high, "high"]

        # Remove zero / negative prices
        invalid_prices = (df["close"] <= 0) | (df["open"] <= 0)
        if invalid_prices.any():
            logger.warning(
                f"clean_price_data: dropping {invalid_prices.sum()} rows "
                "with zero/negative prices."
            )
            df = df[~invalid_prices]

        return df

    # ------------------------------------------------------------------
    # Convenience wrapper
    # ------------------------------------------------------------------

    @staticmethod
    def full_clean(df: pd.DataFrame, ticker_col: str = "ticker") -> pd.DataFrame:
        """Apply a standard cleaning sequence suitable for OHLCV data.

        Steps: validate types → clean prices → forward-fill gaps (≤5 days) →
        remove remaining NaN rows → remove exact duplicates.

        Args:
            df: Raw OHLCV DataFrame.
            ticker_col: Name of the ticker column (used for per-ticker ffill).

        Returns:
            Cleaned DataFrame.
        """
        df = DataCleaner.validate_data_types(df)
        df = DataCleaner.clean_price_data(df)

        if ticker_col in df.columns:
            # Forward-fill per ticker to avoid bleeding across stocks
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            df[numeric_cols] = (
                df.groupby(ticker_col)[numeric_cols]
                .transform(lambda s: s.ffill(limit=5))
            )
        else:
            df = DataCleaner.handle_missing_values(df, strategy="forward_fill", limit=5)

        df = df.dropna()
        df = DataCleaner.remove_duplicates(df, subset=["date", ticker_col] if ticker_col in df.columns else None)
        return df
