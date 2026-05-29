"""Sentiment aggregator for combining multiple sentiment sources."""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from loguru import logger


class SentimentAggregator:
    """Aggregate sentiment from multiple sources."""
    
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        """Initialize sentiment aggregator.
        
        Args:
            weights: Dictionary of source weights (e.g., {'vader': 0.3, 'finbert': 0.7})
        """
        self.weights = weights or {'vader': 0.5, 'finbert': 0.5}
        
    def aggregate_daily_sentiment(
        self,
        vader_sentiment: Optional[pd.DataFrame] = None,
        finbert_sentiment: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """Aggregate daily sentiment from multiple sources.
        
        Args:
            vader_sentiment: DataFrame with VADER sentiment
            finbert_sentiment: DataFrame with FinBERT sentiment
            
        Returns:
            DataFrame with aggregated sentiment
        """
        if vader_sentiment is None and finbert_sentiment is None:
            logger.warning("No sentiment data provided")
            return pd.DataFrame()
        
        # Start with VADER if available
        if vader_sentiment is not None:
            result = vader_sentiment.copy()
            result = result.rename(columns={
                'compound': 'vader_sentiment',
                'article_count': 'vader_articles'
            })
        else:
            # Create empty DataFrame
            result = pd.DataFrame()
        
        # Merge FinBERT if available
        if finbert_sentiment is not None:
            if result.empty:
                result = finbert_sentiment.copy()
                result = result.rename(columns={
                    'finbert_sentiment': 'sentiment',
                    'article_count': 'articles'
                })
            else:
                result = pd.merge(
                    result,
                    finbert_sentiment[['date', 'ticker', 'finbert_sentiment', 'article_count']],
                    on=['date', 'ticker'],
                    how='outer'
                )
        
        # Calculate weighted average
        if 'vader_sentiment' in result.columns and 'finbert_sentiment' in result.columns:
            w_vader = self.weights.get('vader', 0.5)
            w_finbert = self.weights.get('finbert', 0.5)
            
            result['sentiment'] = (
                w_vader * result['vader_sentiment'].fillna(0) +
                w_finbert * result['finbert_sentiment'].fillna(0)
            )
            
            # Normalize weights if they don't sum to 1
            total_weight = w_vader + w_finbert
            if total_weight != 1:
                result['sentiment'] = result['sentiment'] / total_weight
            
            # Total articles
            result['article_count'] = (
                result.get('vader_articles', 0).fillna(0) + 
                result.get('article_count', 0).fillna(0)
            )
        elif 'vader_sentiment' in result.columns:
            result['sentiment'] = result['vader_sentiment']
        elif 'finbert_sentiment' in result.columns:
            result['sentiment'] = result['finbert_sentiment']
        
        # Add sentiment features
        result = self._add_sentiment_features(result)
        
        return result
    
    def _add_sentiment_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived sentiment features.
        
        Args:
            df: DataFrame with sentiment scores
            
        Returns:
            DataFrame with additional features
        """
        if df.empty or 'sentiment' not in df.columns:
            return df
        
        # Rolling averages
        df = df.sort_values(['ticker', 'date'])
        
        for window in [3, 5, 10]:
            df[f'sentiment_ma_{window}'] = df.groupby('ticker')['sentiment'].transform(
                lambda x: x.rolling(window).mean()
            )
            df[f'sentiment_std_{window}'] = df.groupby('ticker')['sentiment'].transform(
                lambda x: x.rolling(window).std()
            )
        
        # Sentiment momentum
        df['sentiment_momentum'] = df.groupby('ticker')['sentiment'].transform(
            lambda x: x.diff()
        )
        
        # Sentiment trend (positive = improving, negative = declining)
        df['sentiment_trend'] = np.sign(df['sentiment_momentum'])
        
        # Extreme sentiment indicator
        df['sentiment_extreme'] = (abs(df['sentiment']) > 0.5).astype(int)
        
        # Volatility of sentiment
        df['sentiment_volatility'] = df.groupby('ticker')['sentiment'].transform(
            lambda x: x.rolling(5).std()
        )
        
        return df
    
    def create_sentiment_sequence(
        self,
        sentiment_df: pd.DataFrame,
        sequence_length: int = 60
    ) -> np.ndarray:
        """Create sequences of sentiment data for model input.
        
        Args:
            sentiment_df: DataFrame with sentiment time series
            sequence_length: Number of timesteps in sequence
            
        Returns:
            Array of sentiment sequences
        """
        if sentiment_df.empty or 'sentiment' not in sentiment_df.columns:
            return np.array([])
        
        sentiment_df = sentiment_df.sort_values('date').reset_index(drop=True)
        sentiment_values = sentiment_df['sentiment'].fillna(0).values
        
        sequences = []
        for i in range(len(sentiment_values) - sequence_length + 1):
            sequences.append(sentiment_values[i:i + sequence_length])
        
        return np.array(sequences)
    
    def merge_with_price_data(
        self,
        price_df: pd.DataFrame,
        sentiment_df: pd.DataFrame,
        date_col: str = 'date',
        ticker_col: str = 'ticker'
    ) -> pd.DataFrame:
        """Merge sentiment data with price data.
        
        Args:
            price_df: DataFrame with price data
            sentiment_df: DataFrame with sentiment data
            date_col: Name of date column
            ticker_col: Name of ticker column
            
        Returns:
            Merged DataFrame
        """
        price_df = price_df.copy()
        sentiment_df = sentiment_df.copy()
        
        # Ensure dates are datetime
        price_df[date_col] = pd.to_datetime(price_df[date_col])
        sentiment_df[date_col] = pd.to_datetime(sentiment_df[date_col])
        
        # Merge
        merged = pd.merge(
            price_df,
            sentiment_df,
            on=[date_col, ticker_col],
            how='left'
        )
        
        # Forward fill sentiment
        merged = merged.sort_values([ticker_col, date_col])
        sentiment_cols = [c for c in merged.columns if 'sentiment' in c.lower()]
        
        for col in sentiment_cols:
            if col in merged.columns:
                merged[col] = merged.groupby(ticker_col)[col].fillna(method='ffill')
                merged[col] = merged[col].fillna(0)  # Fill remaining with neutral
        
        logger.info(f"Merged data: {merged.shape}")
        
        return merged