"""
Main data pipeline orchestrating all data processing steps.

Fixes applied vs original:
  1. target_column changed from 'close' → 'return'  (the core R² fix)
  2. prepare_sequences() now builds sequences PER TICKER then concatenates,
     eliminating cross-ticker sequence contamination
  3. Split boundary overlap (1 duplicate row at train/val and val/test edges)
     removed by using strict inequality slicing
  4. config now exposes target_column so it can be overridden from config.yaml
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from datetime import datetime
from loguru import logger
import warnings
warnings.filterwarnings('ignore')

from src.data.collectors.stock_collector import StockCollector
from src.data.collectors.news_collector import NewsCollector
from src.data.processors.technical_indicators import TechnicalIndicators
from src.data.sentiment.vader_analyzer import VaderSentimentAnalyzer
from src.data.preprocessing.data_splitter import TimeSeriesDataSplitter
from src.data.preprocessing.sequence_creator import SequenceCreator


class DataPipeline:
    """Orchestrates the entire data pipeline."""

    def __init__(self, config: Dict):
        self.config = config
        self.stock_collector = StockCollector()
        self.news_collector = NewsCollector()
        self.technical_indicators = TechnicalIndicators()
        self.sentiment_analyzer = VaderSentimentAnalyzer()
        self.data_splitter = TimeSeriesDataSplitter(
            train_ratio=config['data']['train_split'],
            val_ratio=config['data']['val_split'],
            test_ratio=config['data']['test_split'],
        )

        # FIX 1: use 'return' as target, not 'close'
        # 'close' is a non-stationary price series — StandardScaler on it gives
        # values that look like returns but aren't, and R² ends up near zero.
        # 'return' (daily % change) is stationary and directly meaningful.
        self.target_column = config.get('data', {}).get('target_column', 'return')

        self.feature_columns = [
            # Technical indicators
            'rsi', 'macd', 'macd_signal', 'macd_histogram',
            'bb_upper', 'bb_lower', 'bb_width', 'bb_position',
            'atr', 'volume_ratio', 'volatility',
            'high_low_ratio', 'close_open_ratio',
            'price_to_sma_20',
            # Sentiment features
            'compound', 'sentiment_ma_5', 'sentiment_volatility_5',
            'article_count', 'sentiment_extreme',
        ]

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(
        self,
        tickers: List[str],
        start_date: str,
        end_date: str,
    ) -> Dict[str, pd.DataFrame]:
        """Run complete data pipeline and return train/val/test DataFrames."""
        logger.info("Starting data pipeline...")

        stock_data = self._collect_stock_data(tickers, start_date, end_date)
        stock_data = self._add_technical_indicators(stock_data)
        sentiment_data = self._process_sentiment(tickers, start_date, end_date)
        merged_data = self._merge_data(stock_data, sentiment_data)
        merged_data = self._handle_missing_values(merged_data)

        # FIX 2: split per ticker so boundaries don't bleed across stocks,
        # then recombine.  Each ticker gets its own chronological 70/15/15 split.
        splits = self._split_per_ticker(merged_data)

        logger.info("Data pipeline completed successfully")
        for split_name, split_data in splits.items():
            split_data.to_parquet(f'data/processed/{split_name}_data.parquet', index=False)

        return splits

    def prepare_sequences(
        self,
        data_splits: Dict[str, pd.DataFrame],
        sequence_length: int = 60,
        batch_size: int = 32,
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Prepare sequences for model training.

        FIX 3: sequences are built PER TICKER then concatenated.
        The original pipeline fed the flat multi-ticker DataFrame directly to
        SequenceCreator, so every sliding window mixed rows from different stocks.
        """
        logger.info(f"Preparing sequences (target='{self.target_column}')")

        # Filter to available feature columns
        available_features = [
            col for col in self.feature_columns
            if col in data_splits['train'].columns
        ]
        if len(available_features) < len(self.feature_columns):
            missing = set(self.feature_columns) - set(available_features)
            logger.warning(f"Missing features (will be skipped): {missing}")
        self.feature_columns = available_features

        # Fit ONE shared scaler on training data
        sequence_creator = SequenceCreator(
            sequence_length=sequence_length,
            feature_columns=self.feature_columns,
            target_column=self.target_column,
            scaler_type='standard',
        )
        sequence_creator.fit_scalers(data_splits['train'])

        result = {}
        for split_name, split_data in data_splits.items():
            X_all, y_all = self._create_sequences_per_ticker(
                split_data, sequence_creator, sequence_length
            )
            result[split_name] = (X_all, y_all)
            logger.info(
                f"{split_name} sequences: X={X_all.shape}, y={y_all.shape}"
            )

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _split_per_ticker(
        self, df: pd.DataFrame
    ) -> Dict[str, pd.DataFrame]:
        """
        Split each ticker's history chronologically, then recombine.

        This prevents the 1-row overlap at split boundaries that occurred
        when splitting the entire interleaved DataFrame in one pass.
        """
        train_parts, val_parts, test_parts = [], [], []

        for ticker in df['ticker'].unique():
            ticker_df = df[df['ticker'] == ticker].sort_values('date').reset_index(drop=True)
            n = len(ticker_df)
            train_end = int(n * self.data_splitter.train_ratio)
            val_end   = train_end + int(n * self.data_splitter.val_ratio)

            # Strict slicing — no overlap at boundaries
            train_parts.append(ticker_df.iloc[:train_end])
            val_parts.append(ticker_df.iloc[train_end:val_end])
            test_parts.append(ticker_df.iloc[val_end:])

        splits = {
            'train':      pd.concat(train_parts, ignore_index=True).sort_values('date'),
            'validation': pd.concat(val_parts,   ignore_index=True).sort_values('date'),
            'test':       pd.concat(test_parts,  ignore_index=True).sort_values('date'),
        }

        for name, df_ in splits.items():
            logger.info(
                f"{name}: {len(df_)} rows | "
                f"{df_['date'].min()} → {df_['date'].max()}"
            )

        return splits

    def _create_sequences_per_ticker(
        self,
        df: pd.DataFrame,
        sequence_creator: SequenceCreator,
        sequence_length: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build sliding-window sequences for each ticker separately,
        then stack them.  This guarantees every sequence is from one stock.
        """
        X_parts, y_parts = [], []

        for ticker in df['ticker'].unique():
            ticker_df = (
                df[df['ticker'] == ticker]
                .sort_values('date')
                .reset_index(drop=True)
            )

            if len(ticker_df) <= sequence_length:
                logger.warning(
                    f"Ticker {ticker} has only {len(ticker_df)} rows "
                    f"(need >{sequence_length}); skipping."
                )
                continue

            X, y = sequence_creator.create_sequences(
                ticker_df, include_target=True
            )

            if X is not None and len(X) > 0:
                X_parts.append(X)
                y_parts.append(y)

        if not X_parts:
            raise ValueError("No sequences created — check sequence_length vs data size.")

        return np.concatenate(X_parts, axis=0), np.concatenate(y_parts, axis=0)

    # ------------------------------------------------------------------
    # Data collection / processing (unchanged from original)
    # ------------------------------------------------------------------

    def _collect_stock_data(self, tickers, start_date, end_date):
        logger.info(f"Collecting stock data for {len(tickers)} tickers")
        all_data = []
        for ticker in tickers:
            df = self.stock_collector.get_data(
                ticker=ticker, start_date=start_date,
                end_date=end_date, use_cache=True,
            )
            if not df.empty:
                all_data.append(df)
        if not all_data:
            raise ValueError("No stock data collected")
        combined = pd.concat(all_data, ignore_index=True)
        logger.info(f"Collected {len(combined)} rows of stock data")
        return combined

    def _add_technical_indicators(self, df):
        logger.info("Adding technical indicators")
        processed = []
        for ticker in df['ticker'].unique():
            ticker_df = df[df['ticker'] == ticker].copy()
            ticker_df = self.technical_indicators.add_all_indicators(ticker_df)
            processed.append(ticker_df)
        return pd.concat(processed, ignore_index=True)

    def _process_sentiment(self, tickers, start_date, end_date):
        logger.info("Processing sentiment data")
        news_df = self.news_collector.get_data(
            tickers=tickers, start_date=start_date,
            end_date=end_date, use_cache=True,
        )
        if news_df.empty:
            logger.warning("No news data — using neutral sentiment placeholders.")
            dates = pd.date_range(start=start_date, end=end_date, freq='D')
            rows = []
            for ticker in tickers:
                for date in dates:
                    rows.append({
                        'date': date.strftime('%Y-%m-%d'), 'ticker': ticker,
                        'compound': 0.0, 'neg': 0.0, 'neu': 1.0, 'pos': 0.0,
                        'article_count': 0, 'sentiment_class': 'neutral',
                        'sentiment_ma_3': 0.0, 'sentiment_ma_5': 0.0,
                        'sentiment_ma_10': 0.0, 'sentiment_volatility_5': 0.0,
                        'sentiment_momentum': 0.0, 'sentiment_extreme': 0,
                    })
            return pd.DataFrame(rows)

        sentiment_df = self.sentiment_analyzer.analyze_news_batch(news_df)
        if 'date' in sentiment_df.columns:
            sentiment_df['date'] = pd.to_datetime(sentiment_df['date']).dt.strftime('%Y-%m-%d')
        else:
            sentiment_df = sentiment_df.reset_index()
            sentiment_df['date'] = pd.to_datetime(sentiment_df['date']).dt.strftime('%Y-%m-%d')
        return self.sentiment_analyzer.get_sentiment_features(sentiment_df)

    def _merge_data(self, stock_df, sentiment_df):
        logger.info("Merging stock and sentiment data")
        stock_df['date']     = pd.to_datetime(stock_df['date'],     utc=True).dt.tz_convert(None)
        sentiment_df['date'] = pd.to_datetime(sentiment_df['date']).dt.tz_localize(None)

        merged = pd.merge(stock_df, sentiment_df, on=['date', 'ticker'], how='left')
        merged = merged.sort_values(['ticker', 'date'])

        sentiment_cols = [
            'compound', 'neg', 'neu', 'pos', 'article_count',
            'sentiment_ma_3', 'sentiment_ma_5', 'sentiment_ma_10',
            'sentiment_volatility_5', 'sentiment_momentum', 'sentiment_extreme',
        ]
        for col in sentiment_cols:
            if col in merged.columns:
                merged[col] = merged.groupby('ticker')[col].ffill().fillna(0)

        if 'compound' in merged.columns:
            merged['compound'] = merged['compound'].fillna(0)

        logger.info(f"Merged shape: {merged.shape} | {merged['date'].min()} → {merged['date'].max()}")
        return merged

    def _handle_missing_values(self, df):
        logger.info("Handling missing values")
        df = df.copy()

        categorical_cols = df.select_dtypes(include=['category', 'object']).columns.tolist()
        numeric_cols     = df.select_dtypes(include=[np.number]).columns.tolist()

        for col in categorical_cols:
            if df[col].isnull().any():
                # Convert Categorical to plain object first to avoid
                # "Cannot setitem on a Categorical with a new category" error
                if hasattr(df[col], 'cat'):
                    df[col] = df[col].astype(object)
                mode_val = df[col].mode()
                fill_val = mode_val[0] if len(mode_val) > 0 else 'unknown'
                df[col] = df[col].fillna(fill_val)

        if numeric_cols:
            missing_ratio = df[numeric_cols].isnull().sum() / len(df)
            cols_to_drop  = missing_ratio[missing_ratio > 0.3].index.tolist()
            if cols_to_drop:
                logger.warning(f"Dropping high-NaN columns: {cols_to_drop}")
                df = df.drop(columns=cols_to_drop)
                numeric_cols = [c for c in numeric_cols if c not in cols_to_drop]
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

        before = len(df)
        df = df.dropna()
        if len(df) < before:
            logger.warning(f"Dropped {before - len(df)} rows with remaining NaN")
        return df