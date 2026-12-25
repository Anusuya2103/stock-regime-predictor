"""VADER-based sentiment analysis for financial news.

Changes vs original:
  - Now uses the actual vaderSentiment.SentimentIntensityAnalyzer instead
    of a custom word-count stub.
  - Falls back gracefully if vaderSentiment is not installed.
  - Sentiment features are still available as placeholders (zeros) when
    real news data or the library is unavailable — this is explicitly
    logged so the user understands what they are receiving.
"""

import pandas as pd
import numpy as np
from typing import Dict
from loguru import logger

# Try to import the real VADER library
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER_AVAILABLE = True
except ImportError:
    _VADER_AVAILABLE = False
    logger.warning(
        "vaderSentiment library not found. "
        "Install it with: pip install vaderSentiment\n"
        "Sentiment scores will default to 0 (neutral) until it is installed."
    )


class VaderSentimentAnalyzer:
    """Sentiment analysis using the VADER lexicon.

    Uses the official vaderSentiment library when available.
    Falls back to neutral-zero scores so the pipeline never crashes
    just because news data or the library is absent.
    """

    def __init__(self) -> None:
        if _VADER_AVAILABLE:
            self._analyzer = SentimentIntensityAnalyzer()
            logger.info("VaderSentimentAnalyzer: using real vaderSentiment library.")
        else:
            self._analyzer = None
            logger.warning(
                "VaderSentimentAnalyzer: running in neutral-fallback mode. "
                "All sentiment scores will be 0."
            )

    # ------------------------------------------------------------------
    # Single-text analysis
    # ------------------------------------------------------------------

    def analyze_text(self, text: str) -> Dict[str, float]:
        """Analyse the sentiment of a single text string.

        Args:
            text: Arbitrary text (news headline, article body, etc.)

        Returns:
            Dict with keys 'neg', 'neu', 'pos', 'compound' in [−1, 1].
        """
        if self._analyzer is None or not text or not text.strip():
            return {"neg": 0.0, "neu": 1.0, "pos": 0.0, "compound": 0.0}

        try:
            scores = self._analyzer.polarity_scores(str(text))
            return {
                "neg": float(scores.get("neg", 0.0)),
                "neu": float(scores.get("neu", 1.0)),
                "pos": float(scores.get("pos", 0.0)),
                "compound": float(scores.get("compound", 0.0)),
            }
        except Exception as exc:
            logger.debug(f"analyze_text error: {exc}")
            return {"neg": 0.0, "neu": 1.0, "pos": 0.0, "compound": 0.0}

    # ------------------------------------------------------------------
    # Batch analysis
    # ------------------------------------------------------------------

    def analyze_news_batch(self, news_df: pd.DataFrame) -> pd.DataFrame:
        """Analyse sentiment for a batch of news articles and aggregate by date/ticker.

        Args:
            news_df: DataFrame with columns title, description, content,
                     date, ticker.

        Returns:
            Daily-aggregated sentiment DataFrame with columns:
            date, ticker, neg, neu, pos, compound, article_count,
            sentiment_class.
        """
        if news_df.empty:
            logger.warning("analyze_news_batch: received empty DataFrame.")
            return pd.DataFrame()

        logger.info(f"Analysing sentiment for {len(news_df)} news articles.")

        # Build combined text
        news_df = news_df.copy()
        news_df["combined_text"] = (
            news_df.get("title", pd.Series("", index=news_df.index)).fillna("") + " "
            + news_df.get("description", pd.Series("", index=news_df.index)).fillna("") + " "
            + news_df.get("content", pd.Series("", index=news_df.index)).fillna("")
        )

        sentiments = [self.analyze_text(t) for t in news_df["combined_text"]]
        sentiment_df = pd.DataFrame(sentiments, index=news_df.index)
        news_df = pd.concat([news_df, sentiment_df], axis=1)

        # Aggregate by date + ticker
        if "date" in news_df.columns and "ticker" in news_df.columns:
            daily = (
                news_df.groupby(["date", "ticker"])
                .agg(
                    neg=("neg", "mean"),
                    neu=("neu", "mean"),
                    pos=("pos", "mean"),
                    compound=("compound", "mean"),
                    article_count=("title", "count"),
                )
                .reset_index()
            )

            daily["sentiment_class"] = pd.cut(
                daily["compound"],
                bins=[-1.01, -0.05, 0.05, 1.01],
                labels=["negative", "neutral", "positive"],
            )

            logger.info(
                f"analyze_news_batch: aggregated to {len(daily)} daily sentiment rows."
            )
            return daily

        return news_df

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------

    def get_sentiment_features(self, sentiment_df: pd.DataFrame) -> pd.DataFrame:
        """Add rolling sentiment features used as model inputs.

        Features added per ticker (grouped):
          - sentiment_ma_3, sentiment_ma_5, sentiment_ma_10  (rolling means)
          - sentiment_volatility_5                            (rolling std)
          - sentiment_momentum                               (1-day diff)
          - sentiment_extreme                                (|compound| > 0.5)

        Args:
            sentiment_df: Daily sentiment DataFrame from analyze_news_batch().

        Returns:
            DataFrame with additional feature columns.
        """
        df = sentiment_df.copy()
        df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

        if "ticker" in df.columns:
            grp = df.groupby("ticker")["compound"]
            for w in [3, 5, 10]:
                df[f"sentiment_ma_{w}"] = grp.transform(
                    lambda s: s.rolling(w, min_periods=1).mean()
                )
            df["sentiment_volatility_5"] = grp.transform(
                lambda s: s.rolling(5, min_periods=1).std().fillna(0.0)
            )
            df["sentiment_momentum"] = grp.transform(lambda s: s.diff().fillna(0.0))
        else:
            for w in [3, 5, 10]:
                df[f"sentiment_ma_{w}"] = df["compound"].rolling(w, min_periods=1).mean()
            df["sentiment_volatility_5"] = df["compound"].rolling(5, min_periods=1).std().fillna(0.0)
            df["sentiment_momentum"] = df["compound"].diff().fillna(0.0)

        df["sentiment_extreme"] = (df["compound"].abs() > 0.5).astype(int)

        return df
