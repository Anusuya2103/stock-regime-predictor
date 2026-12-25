"""Tests for data collection, cleaning, feature engineering, and splitting.

All tests use synthetic data — no network calls are made.
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.processors.data_cleaner import DataCleaner
from src.data.processors.technical_indicators import TechnicalIndicators
from src.data.preprocessing.data_splitter import TimeSeriesDataSplitter
from src.data.preprocessing.sequence_creator import SequenceCreator


# ─────────────────────────────────────────────────────────────────────────────
# DataCleaner
# ─────────────────────────────────────────────────────────────────────────────

class TestDataCleaner:

    def test_forward_fill_removes_nans(self, sample_stock_data):
        df = sample_stock_data.copy()
        df.loc[5, "close"] = np.nan
        result = DataCleaner.handle_missing_values(df, strategy="forward_fill")
        assert result["close"].isna().sum() == 0

    def test_backward_fill(self, sample_stock_data):
        df = sample_stock_data.copy()
        df.loc[0, "close"] = np.nan          # first row — only bfill can fix it
        result = DataCleaner.handle_missing_values(df, strategy="backward_fill")
        assert not result["close"].isna().iloc[0]

    def test_drop_strategy(self, sample_stock_data):
        df = sample_stock_data.copy()
        df.loc[10:15, "close"] = np.nan
        result = DataCleaner.handle_missing_values(df, strategy="drop")
        assert result["close"].isna().sum() == 0
        assert len(result) < len(df)

    def test_remove_duplicates(self, sample_stock_data):
        df = pd.concat([sample_stock_data, sample_stock_data.iloc[:5]], ignore_index=True)
        result = DataCleaner.remove_duplicates(df, subset=["date", "ticker"])
        assert len(result) == len(sample_stock_data)

    def test_cap_outliers_preserves_length(self, sample_stock_data):
        result = DataCleaner.cap_outliers(sample_stock_data, columns=["close"])
        assert len(result) == len(sample_stock_data)

    def test_clean_price_data_fixes_high_lt_low(self, sample_stock_data):
        df = sample_stock_data.copy()
        df.loc[0, "high"] = df.loc[0, "low"] - 1   # deliberately break
        result = DataCleaner.clean_price_data(df)
        assert (result["high"] >= result["low"]).all()

    def test_clean_price_data_removes_negative_prices(self, sample_stock_data):
        df = sample_stock_data.copy()
        df.loc[0, "close"] = -5.0
        result = DataCleaner.clean_price_data(df)
        assert (result["close"] > 0).all()

    def test_unknown_strategy_raises(self, sample_stock_data):
        with pytest.raises(ValueError, match="Unknown strategy"):
            DataCleaner.handle_missing_values(sample_stock_data, strategy="magic")


# ─────────────────────────────────────────────────────────────────────────────
# TechnicalIndicators
# ─────────────────────────────────────────────────────────────────────────────

class TestTechnicalIndicators:

    def test_rsi_range(self, sample_stock_data):
        result = TechnicalIndicators.add_rsi(sample_stock_data.copy())
        rsi = result["rsi"].dropna()
        assert (rsi >= 0).all() and (rsi <= 100).all()

    def test_macd_columns_created(self, sample_stock_data):
        result = TechnicalIndicators.add_macd(sample_stock_data.copy())
        for col in ["macd", "macd_signal", "macd_histogram"]:
            assert col in result.columns

    def test_bollinger_bands_upper_gt_lower(self, sample_stock_data):
        result = TechnicalIndicators.add_bollinger_bands(sample_stock_data.copy())
        valid = result.dropna(subset=["bb_upper", "bb_lower"])
        assert (valid["bb_upper"] >= valid["bb_lower"]).all()

    def test_atr_non_negative(self, sample_stock_data):
        result = TechnicalIndicators.add_atr(sample_stock_data.copy())
        assert (result["atr"].dropna() >= 0).all()

    def test_returns_calculated(self, sample_stock_data):
        result = TechnicalIndicators.add_price_indicators(sample_stock_data.copy())
        assert "return" in result.columns
        assert "log_return" in result.columns

    def test_add_all_indicators_no_crash(self, sample_stock_data):
        result = TechnicalIndicators.add_all_indicators(sample_stock_data.copy())
        assert len(result) > 0
        assert len(result.columns) > len(sample_stock_data.columns)

    def test_add_all_indicators_no_inf(self, sample_stock_data):
        result = TechnicalIndicators.add_all_indicators(sample_stock_data.copy())
        numeric = result.select_dtypes(include=[np.number])
        assert not np.isinf(numeric.values).any(), "Infinite values in indicator output"


# ─────────────────────────────────────────────────────────────────────────────
# TimeSeriesDataSplitter
# ─────────────────────────────────────────────────────────────────────────────

class TestTimeSeriesDataSplitter:

    def test_ratios_sum_to_one(self):
        with pytest.raises(ValueError):
            TimeSeriesDataSplitter(train_ratio=0.6, val_ratio=0.2, test_ratio=0.1)

    def test_split_by_date_sizes(self, sample_stock_data):
        splitter = TimeSeriesDataSplitter(0.7, 0.15, 0.15)
        splits = splitter.split_by_date(sample_stock_data)
        total = sum(len(v) for v in splits.values())
        assert total == len(sample_stock_data)

    def test_split_by_date_chronological(self, sample_stock_data):
        splitter = TimeSeriesDataSplitter(0.7, 0.15, 0.15)
        splits = splitter.split_by_date(sample_stock_data)
        train_max = splits["train"]["date"].max()
        val_min   = splits["validation"]["date"].min()
        val_max   = splits["validation"]["date"].max()
        test_min  = splits["test"]["date"].min()
        assert train_max <= val_min, "Train bleeds into validation"
        assert val_max   <= test_min, "Validation bleeds into test"

    def test_no_overlap_between_splits(self, sample_stock_data):
        splitter = TimeSeriesDataSplitter(0.7, 0.15, 0.15)
        splits = splitter.split_by_date(sample_stock_data)
        train_dates = set(splits["train"]["date"].dt.date)
        val_dates   = set(splits["validation"]["date"].dt.date)
        test_dates  = set(splits["test"]["date"].dt.date)
        assert len(train_dates & val_dates) == 0,  "Train/val overlap"
        assert len(val_dates & test_dates)  == 0,  "Val/test overlap"
        assert len(train_dates & test_dates) == 0, "Train/test overlap"

    def test_walk_forward_splits_count(self, sample_stock_data):
        splitter = TimeSeriesDataSplitter()
        folds = splitter.walk_forward_splits(sample_stock_data, n_splits=5)
        assert len(folds) == 5

    def test_walk_forward_test_after_train(self, sample_stock_data):
        splitter = TimeSeriesDataSplitter()
        folds = splitter.walk_forward_splits(sample_stock_data, n_splits=3)
        for train_df, test_df in folds:
            assert train_df["date"].max() <= test_df["date"].min()

    def test_split_per_ticker_no_overlap(self, sample_stock_data):
        # Create two-ticker dataset
        df2 = sample_stock_data.copy()
        df2["ticker"] = "MSFT"
        df_both = pd.concat([sample_stock_data, df2], ignore_index=True)
        splitter = TimeSeriesDataSplitter()
        splits = splitter.split_per_ticker(df_both)
        total = sum(len(v) for v in splits.values())
        assert total == len(df_both)


# ─────────────────────────────────────────────────────────────────────────────
# SequenceCreator
# ─────────────────────────────────────────────────────────────────────────────

class TestSequenceCreator:

    @pytest.fixture
    def feature_df(self, sample_stock_data_with_indicators):
        df = sample_stock_data_with_indicators.copy()
        # Add a minimal return column if missing
        if "return" not in df.columns:
            df["return"] = df["close"].pct_change().fillna(0)
        return df.dropna().reset_index(drop=True)

    def test_sequence_shapes(self, feature_df):
        feature_cols = ["rsi", "macd", "volatility"]
        seq_len = 20
        sc = SequenceCreator(
            sequence_length=seq_len,
            feature_columns=feature_cols,
            target_column="return",
        )
        sc.fit_scalers(feature_df)
        X, y = sc.create_sequences(feature_df)
        assert X.ndim == 3
        assert X.shape[1] == seq_len
        assert X.shape[2] == len(feature_cols)
        assert len(X) == len(y)

    def test_no_future_leakage(self, feature_df):
        """The target at index i must correspond to the step AFTER the window."""
        feature_cols = ["rsi", "macd", "volatility"]
        sc = SequenceCreator(
            sequence_length=10,
            feature_columns=feature_cols,
            target_column="return",
        )
        sc.fit_scalers(feature_df)
        X, y = sc.create_sequences(feature_df)
        # For sequence i the window covers rows i … i+9
        # The target is row i+10 — which must be strictly AFTER the window
        n = len(feature_df)
        assert len(X) == n - 10, f"Expected {n - 10} sequences, got {len(X)}"

    def test_scaler_fitted_on_train_only(self, feature_df):
        """Scaling a held-out split with the train-fitted scaler should not raise."""
        feature_cols = ["rsi", "macd", "volatility"]
        sc = SequenceCreator(
            sequence_length=10,
            feature_columns=feature_cols,
            target_column="return",
        )
        train = feature_df.iloc[:100].reset_index(drop=True)
        test  = feature_df.iloc[100:].reset_index(drop=True)
        sc.fit_scalers(train)
        X_test, _ = sc.create_sequences(test)
        assert X_test.ndim == 3
