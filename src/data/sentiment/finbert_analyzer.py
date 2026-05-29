"""FinBERT sentiment analysis for financial text."""

import os
import torch
import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from loguru import logger
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class FinbertSentimentAnalyzer:
    """Sentiment analysis using FinBERT model."""
    
    def __init__(self, model_name: str = "ProsusAI/finbert"):
        """Initialize FinBERT sentiment analyzer.
        
        Args:
            model_name: Name or path of FinBERT model
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        try:
            logger.info(f"Loading FinBERT model: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info("FinBERT model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load FinBERT: {e}")
            raise
    
    def analyze_text(self, text: str) -> Dict[str, float]:
        """Analyze sentiment of a single text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with sentiment probabilities
        """
        if not text or not isinstance(text, str):
            return {'positive': 0.33, 'negative': 0.33, 'neutral': 0.34}
        
        try:
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)[0]
            
            # Model outputs: positive, negative, neutral
            return {
                'positive': probs[0].item(),
                'negative': probs[1].item(),
                'neutral': probs[2].item()
            }
        except Exception as e:
            logger.warning(f"Error analyzing text: {e}")
            return {'positive': 0.33, 'negative': 0.33, 'neutral': 0.34}
    
    def analyze_batch(
        self,
        texts: List[str],
        batch_size: int = 32
    ) -> List[Dict[str, float]]:
        """Analyze sentiment for a batch of texts.
        
        Args:
            texts: List of texts to analyze
            batch_size: Batch size for processing
            
        Returns:
            List of sentiment dictionaries
        """
        results = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            try:
                inputs = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=512
                ).to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    probs = torch.softmax(outputs.logits, dim=-1)
                
                for prob in probs:
                    results.append({
                        'positive': prob[0].item(),
                        'negative': prob[1].item(),
                        'neutral': prob[2].item()
                    })
                    
            except Exception as e:
                logger.warning(f"Error in batch: {e}")
                # Add default sentiment for failed items
                for _ in range(len(batch)):
                    results.append({'positive': 0.33, 'negative': 0.33, 'neutral': 0.34})
        
        logger.info(f"Analyzed {len(results)} texts with FinBERT")
        
        return results
    
    def analyze_news_batch(
        self,
        news_df: pd.DataFrame,
        text_column: str = 'title'
    ) -> pd.DataFrame:
        """Analyze sentiment for news articles.
        
        Args:
            news_df: DataFrame with news articles
            text_column: Column containing text to analyze
            
        Returns:
            DataFrame with sentiment scores
        """
        texts = news_df[text_column].fillna('').tolist()
        sentiments = self.analyze_batch(texts)
        
        # Add sentiment to DataFrame
        sentiment_df = pd.DataFrame(sentiments)
        news_df = pd.concat([news_df.reset_index(drop=True), sentiment_df], axis=1)
        
        # Calculate compound score
        news_df['finbert_compound'] = (
            news_df['positive'] - news_df['negative']
        )
        
        return news_df
    
    def aggregate_by_date(
        self,
        news_df: pd.DataFrame,
        date_column: str = 'date'
    ) -> pd.DataFrame:
        """Aggregate sentiment by date.
        
        Args:
            news_df: DataFrame with sentiment scores
            date_column: Column containing dates
            
        Returns:
            DataFrame with daily aggregated sentiment
        """
        if 'date' not in news_df.columns:
            return pd.DataFrame()
        
        daily = news_df.groupby(date_column).agg({
            'positive': 'mean',
            'negative': 'mean',
            'neutral': 'mean',
            'finbert_compound': 'mean',
            'title': 'count'
        }).reset_index()
        
        daily.columns = [
            'date', 'positive', 'negative', 'neutral', 
            'finbert_sentiment', 'article_count'
        ]
        
        return daily