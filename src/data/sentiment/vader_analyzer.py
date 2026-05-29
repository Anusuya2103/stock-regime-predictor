"""
VADER sentiment analysis for financial news
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Union
from loguru import logger

class VaderSentimentAnalyzer:
    """Sentiment analysis using VADER (simplified version)"""
    
    def __init__(self):
        """Initialize sentiment analyzer"""
        logger.info("VADER sentiment analyzer initialized")
    
    def analyze_text(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment of a single text
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with sentiment scores
        """
        # Simple mock implementation
        # In production, use actual VADER or FinBERT
        words = text.lower().split()
        
        positive_words = ['good', 'great', 'excellent', 'positive', 'up', 'gain', 'profit', 'growth']
        negative_words = ['bad', 'poor', 'negative', 'down', 'loss', 'decline', 'risk', 'crisis']
        
        pos_count = sum(1 for w in words if w in positive_words)
        neg_count = sum(1 for w in words if w in negative_words)
        
        total = pos_count + neg_count
        if total == 0:
            compound = 0
        else:
            compound = (pos_count - neg_count) / total
        
        return {
            'neg': max(0, -compound) if compound < 0 else 0,
            'neu': 1 - abs(compound),
            'pos': max(0, compound) if compound > 0 else 0,
            'compound': compound
        }
    
    def analyze_news_batch(self, news_df: pd.DataFrame) -> pd.DataFrame:
        """
        Analyze sentiment for a batch of news articles
        
        Args:
            news_df: DataFrame with 'title', 'description', 'content' columns
            
        Returns:
            DataFrame with sentiment scores added
        """
        logger.info(f"Analyzing sentiment for {len(news_df)} news articles")
        
        # Create combined text for analysis
        news_df['combined_text'] = news_df['title'].fillna('') + ' ' + \
                                   news_df['description'].fillna('') + ' ' + \
                                   news_df['content'].fillna('')
        
        # Analyze sentiment for each article
        sentiments = []
        for text in news_df['combined_text']:
            sentiments.append(self.analyze_text(text))
        
        # Add sentiment scores to dataframe
        sentiment_df = pd.DataFrame(sentiments)
        news_df = pd.concat([news_df, sentiment_df], axis=1)
        
        # Aggregate by date and ticker
        if 'date' in news_df.columns and 'ticker' in news_df.columns:
            daily_sentiment = news_df.groupby(['date', 'ticker']).agg({
                'neg': 'mean',
                'neu': 'mean',
                'pos': 'mean',
                'compound': 'mean',
                'title': 'count'
            }).rename(columns={'title': 'article_count'})
            
            # Add sentiment classification
            daily_sentiment['sentiment_class'] = pd.cut(
                daily_sentiment['compound'],
                bins=[-1, -0.05, 0.05, 1],
                labels=['negative', 'neutral', 'positive']
            )
            
            logger.info(f"Generated daily sentiment for {len(daily_sentiment)} days")
            return daily_sentiment.reset_index()
        
        return news_df
    
    def get_sentiment_features(self, sentiment_df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract sentiment features for model input
        
        Args:
            sentiment_df: DataFrame with daily sentiment scores
            
        Returns:
            DataFrame with engineered sentiment features
        """
        df = sentiment_df.copy()
        
        # Rolling sentiment averages
        for window in [3, 5, 10]:
            df[f'sentiment_ma_{window}'] = df['compound'].rolling(window).mean()
            df[f'sentiment_volatility_{window}'] = df['compound'].rolling(window).std()
        
        # Sentiment momentum
        df['sentiment_momentum'] = df['compound'].diff()
        
        # Sentiment extremes
        df['sentiment_extreme'] = (abs(df['compound']) > 0.5).astype(int)
        
        return df
