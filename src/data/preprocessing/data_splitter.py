"""Chronological data splitting utilities for financial time series.

Temporal leakage prevention rules enforced here:
  1. Data is ALWAYS sorted by date before splitting.
  2. Split boundaries are computed on a per-ticker basis so a long
     history for one stock does not shift the boundary for another.
  3. The returned splits have no overlapping rows.
  4. Walk-forward (expanding window) splits are provided for
     out-of-sample evaluation.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from loguru import logger


class TimeSeriesDataSplitter:
    """Chronological train / validation / test splitting for time series.

    Args:
        train_ratio: Fraction of data for training   (default 0.70).
        val_ratio:   Fraction of data for validation (default 0.15).
        test_ratio:  Fraction of data for testing    (default 0.15).
    """

    def __init__(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    ) -> None:
        total = train_ratio + val_ratio + test_ratio
        if not np.isclose(total, 1.0):
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must equal 1.0, got {total:.4f}."
            )
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio

    # ------------------------------------------------------------------
    # Single-dataset split
    # ------------------------------------------------------------------

    def split_by_date(
        self,
        df: pd.DataFrame,
        date_column: str = "date",
    ) -> Dict[str, pd.DataFrame]:
        """Split a DataFrame chronologically into train / val / test.

        The split is performed on the full DataFrame (not per ticker).
        Use split_per_ticker() when the DataFrame contains multiple stocks.

        Args:
            df:          Input DataFrame — MUST have a date column.
            date_column: Name of the date column.

        Returns:
            Dict with keys 'train', 'validation', 'test'.
        """
        df = df.sort_values(date_column).reset_index(drop=True)
        n = len(df)
        train_end = int(n * self.train_ratio)
        val_end = train_end + int(n * self.val_ratio)

        # Strict slicing — no row appears in two splits
        splits = {
            "train":      df.iloc[:train_end].copy(),
            "validation": df.iloc[train_end:val_end].copy(),
            "test":       df.iloc[val_end:].copy(),
        }

        for name, part in splits.items():
            logger.info(
                f"split_by_date | {name}: {len(part):,} rows | "
                f"{part[date_column].min()} → {part[date_column].max()}"
            )
        return splits

    # ------------------------------------------------------------------
    # Per-ticker split (recommended for multi-stock DataFrames)
    # ------------------------------------------------------------------

    def split_per_ticker(
        self,
        df: pd.DataFrame,
        date_column: str = "date",
        ticker_column: str = "ticker",
    ) -> Dict[str, pd.DataFrame]:
        """Split each ticker's history independently, then recombine.

        Each ticker gets its own chronological 70/15/15 boundary so that
        a stock with more data doesn't push the boundary date forward for
        all other stocks.  This eliminates cross-ticker sequence
        contamination at split edges.

        Args:
            df:             Multi-ticker DataFrame.
            date_column:    Name of the date column.
            ticker_column:  Name of the ticker column.

        Returns:
            Dict with keys 'train', 'validation', 'test'.
        """
        train_parts: List[pd.DataFrame] = []
        val_parts:   List[pd.DataFrame] = []
        test_parts:  List[pd.DataFrame] = []

        for ticker in df[ticker_column].unique():
            tkdf = (
                df[df[ticker_column] == ticker]
                .sort_values(date_column)
                .reset_index(drop=True)
            )
            n = len(tkdf)
            train_end = int(n * self.train_ratio)
            val_end   = train_end + int(n * self.val_ratio)

            train_parts.append(tkdf.iloc[:train_end])
            val_parts.append(  tkdf.iloc[train_end:val_end])
            test_parts.append( tkdf.iloc[val_end:])

        splits = {
            "train":      pd.concat(train_parts, ignore_index=True).sort_values(date_column),
            "validation": pd.concat(val_parts,   ignore_index=True).sort_values(date_column),
            "test":       pd.concat(test_parts,  ignore_index=True).sort_values(date_column),
        }

        for name, part in splits.items():
            logger.info(
                f"split_per_ticker | {name}: {len(part):,} rows | "
                f"{part[date_column].min()} → {part[date_column].max()}"
            )
        return splits

    # ------------------------------------------------------------------
    # Walk-forward (expanding-window) splits
    # ------------------------------------------------------------------

    def walk_forward_splits(
        self,
        df: pd.DataFrame,
        n_splits: int = 5,
        date_column: str = "date",
        min_train_ratio: float = 0.5,
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Generate expanding-window walk-forward validation splits.

        In each split the training window grows and the test window slides
        forward, ensuring that test data is always strictly after training
        data.

        Args:
            df:               Input DataFrame sorted by date.
            n_splits:         Number of train/test folds.
            date_column:      Name of the date column.
            min_train_ratio:  Minimum fraction of data used for the first
                              training fold.

        Returns:
            List of (train_df, test_df) tuples ordered chronologically.
        """
        df = df.sort_values(date_column).reset_index(drop=True)
        n = len(df)

        min_train = int(n * min_train_ratio)
        remaining = n - min_train
        fold_size = max(1, remaining // n_splits)

        folds: List[Tuple[pd.DataFrame, pd.DataFrame]] = []
        for i in range(n_splits):
            test_start = min_train + i * fold_size
            test_end   = min(test_start + fold_size, n)

            if test_start >= n:
                break

            train_df = df.iloc[:test_start].copy()
            test_df  = df.iloc[test_start:test_end].copy()

            logger.info(
                f"WF fold {i + 1}/{n_splits} | "
                f"train: {len(train_df):,} rows, "
                f"test: {len(test_df):,} rows | "
                f"test window: {test_df[date_column].min()} → "
                f"{test_df[date_column].max()}"
            )
            folds.append((train_df, test_df))

        return folds

    # ------------------------------------------------------------------
    # Date-boundary split
    # ------------------------------------------------------------------

    def split_by_cutoff_dates(
        self,
        df: pd.DataFrame,
        train_end: str,
        val_end: str,
        date_column: str = "date",
    ) -> Dict[str, pd.DataFrame]:
        """Split by explicit cutoff dates rather than by ratio.

        Useful when you want results to be reproducible regardless of
        how much historical data is available.

        Args:
            df:           Input DataFrame.
            train_end:    Exclusive end date for training set.
            val_end:      Exclusive end date for validation set.
                          Everything after this goes into test.
            date_column:  Name of the date column.

        Returns:
            Dict with keys 'train', 'validation', 'test'.
        """
        df = df.sort_values(date_column).reset_index(drop=True)
        d = pd.to_datetime(df[date_column])

        train_mask = d < pd.Timestamp(train_end)
        val_mask   = (d >= pd.Timestamp(train_end)) & (d < pd.Timestamp(val_end))
        test_mask  = d >= pd.Timestamp(val_end)

        splits = {
            "train":      df[train_mask].copy(),
            "validation": df[val_mask].copy(),
            "test":       df[test_mask].copy(),
        }

        for name, part in splits.items():
            logger.info(
                f"split_by_cutoff | {name}: {len(part):,} rows | "
                f"{part[date_column].min()} → {part[date_column].max()}"
            )
        return splits
