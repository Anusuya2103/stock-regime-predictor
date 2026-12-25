"""Stock market data collector using yfinance.

Design notes:
  - Uses yfinance auto_adjust=True (adjusted closes) so splits/dividends
    don't create artificial jumps in the price series.
  - Column names are lowercased and standardised on download.
  - Caching via BaseCollector prevents redundant API calls.
  - Validation checks are run after each fetch.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Optional
from datetime import datetime, timedelta
from loguru import logger

from .base_collector import BaseCollector


class StockCollector(BaseCollector):
    """Collect daily OHLCV stock data from Yahoo Finance."""

    def __init__(self, cache_dir: str = "data/raw", cache_duration_hours: int = 24) -> None:
        super().__init__(cache_dir, cache_duration_hours)

    # ------------------------------------------------------------------
    # Core fetch
    # ------------------------------------------------------------------

    def fetch_data(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        interval: str = "1d",
    ) -> pd.DataFrame:
        """Download OHLCV data for a single ticker.

        Uses adjusted prices (auto_adjust=True) so split and dividend events
        do not create artificial discontinuities in the return series.

        Args:
            ticker:     Yahoo Finance ticker symbol (e.g. 'AAPL').
            start_date: Inclusive start date string 'YYYY-MM-DD'.
            end_date:   Exclusive end date string 'YYYY-MM-DD'.
            interval:   Bar size — '1d' (daily) is the only supported
                        interval for multi-year histories.

        Returns:
            Cleaned DataFrame with columns: date, open, high, low, close,
            volume, ticker.  Returns an empty DataFrame on failure.
        """
        logger.info(f"Fetching {ticker} from {start_date} to {end_date} ({interval})")

        try:
            ticker_obj = yf.Ticker(ticker)
            df = ticker_obj.history(
                start=start_date,
                end=end_date,
                interval=interval,
                auto_adjust=True,   # adjusted closes — no artificial splits
                actions=False,      # skip dividends / stock-split columns
            )
        except Exception as exc:
            logger.error(f"yfinance error for {ticker}: {exc}")
            return pd.DataFrame()

        if df is None or df.empty:
            logger.warning(f"No data returned for {ticker}.")
            return pd.DataFrame()

        # Standardise index / column names
        df = df.reset_index()
        df.columns = [str(c).lower().strip() for c in df.columns]

        # yfinance returns a timezone-aware DatetimeTZDtype column; strip tz
        date_col = "date" if "date" in df.columns else df.columns[0]
        df[date_col] = pd.to_datetime(df[date_col]).dt.tz_localize(None)
        if date_col != "date":
            df = df.rename(columns={date_col: "date"})

        # Keep only standard OHLCV columns
        keep = [c for c in ["date", "open", "high", "low", "close", "volume"] if c in df.columns]
        df = df[keep].copy()

        # Type coercion
        for col in ["open", "high", "low", "close"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "volume" in df.columns:
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0).astype("int64")

        # Drop rows with invalid prices
        df = df.dropna(subset=["close"])
        df = df[df["close"] > 0]

        df["ticker"] = ticker
        df = df.sort_values("date").reset_index(drop=True)

        logger.info(
            f"Fetched {len(df)} rows for {ticker} "
            f"({df['date'].min().date()} → {df['date'].max().date()})"
        )
        return df

    # ------------------------------------------------------------------
    # Multi-ticker fetch
    # ------------------------------------------------------------------

    def fetch_multiple_stocks(
        self,
        tickers: List[str],
        start_date: str,
        end_date: str,
        interval: str = "1d",
    ) -> pd.DataFrame:
        """Fetch data for multiple tickers and stack into one DataFrame.

        Args:
            tickers:    List of ticker symbols.
            start_date: Inclusive start date.
            end_date:   Exclusive end date.
            interval:   Bar size.

        Returns:
            Stacked DataFrame with a 'ticker' column.
        """
        all_data = []
        for ticker in tickers:
            df = self.fetch_data(ticker, start_date, end_date, interval)
            if not df.empty:
                all_data.append(df)
            else:
                logger.warning(f"Skipping {ticker} — no data returned.")

        if not all_data:
            logger.error("No stock data could be collected for any ticker.")
            return pd.DataFrame()

        combined = pd.concat(all_data, ignore_index=True)
        logger.info(
            f"fetch_multiple_stocks: {len(combined)} total rows, "
            f"{combined['ticker'].nunique()} tickers."
        )
        return combined

    # ------------------------------------------------------------------
    # Market indices helper
    # ------------------------------------------------------------------

    def get_market_indices(
        self,
        years: int = 5,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch S&P 500, NASDAQ, DOW and VIX index data.

        Args:
            years:      How many years of history to fetch (used if
                        start_date / end_date not provided).
            start_date: Override start date.
            end_date:   Override end date.

        Returns:
            Wide DataFrame indexed by date with one column per index.
        """
        indices = {
            "sp500":  "^GSPC",
            "nasdaq": "^IXIC",
            "dow":    "^DJI",
            "vix":    "^VIX",
        }

        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365 * years)).strftime("%Y-%m-%d")

        all_data = []
        for name, symbol in indices.items():
            df = self.fetch_data(symbol, start_date, end_date)
            if not df.empty:
                sub = df[["date", "close"]].rename(columns={"close": name})
                all_data.append(sub)

        if not all_data:
            return pd.DataFrame()

        result = all_data[0]
        for df in all_data[1:]:
            result = pd.merge(result, df, on="date", how="outer")

        return result.sort_values("date").reset_index(drop=True)
