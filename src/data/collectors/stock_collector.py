"""
Stock data collector using yfinance
"""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Optional, Tuple
from datetime import datetime, timedelta
from loguru import logger
from .base_collector import BaseCollector

class StockCollector(BaseCollector):
    """Collects stock market data from yfinance"""
    
    def __init__(self, cache_dir: str = "data/raw"):
        super().__init__(cache_dir)
        
    def fetch_data(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Fetch stock data using yfinance
        
        Args:
            ticker: Stock ticker symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            interval: Data interval (1d, 1h, etc.)
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            logger.info(f"Fetching {ticker} data from {start_date} to {end_date}")
            
            stock = yf.Ticker(ticker)
            df = stock.history(
                start=start_date,
                end=end_date,
                interval=interval
            )
            
            if df.empty:
                logger.warning(f"No data found for {ticker}")
                return pd.DataFrame()
            
            # Reset index to make date a column
            df = df.reset_index()
            
            # Clean column names
            df.columns = [col.lower() for col in df.columns]
            
            # Add metadata
            df['ticker'] = ticker
            
            logger.info(f"Successfully fetched {len(df)} rows for {ticker}")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching {ticker} data: {e}")
            return pd.DataFrame()
    
    def fetch_multiple_stocks(
        self,
        tickers: List[str],
        start_date: str,
        end_date: str,
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Fetch data for multiple stocks
        
        Args:
            tickers: List of stock tickers
            start_date: Start date
            end_date: End date
            interval: Data interval
            
        Returns:
            Combined DataFrame with all stocks
        """
        all_data = []
        
        for ticker in tickers:
            df = self.fetch_data(ticker, start_date, end_date, interval)
            if not df.empty:
                all_data.append(df)
        
        if all_data:
            return pd.concat(all_data, ignore_index=True)
        return pd.DataFrame()
    
    def get_market_indices(self) -> pd.DataFrame:
        """Fetch market indices data (S&P 500, VIX, etc.)"""
        indices = {
            'sp500': '^GSPC',
            'nasdaq': '^IXIC',
            'dow': '^DJI',
            'vix': '^VIX'
        }
        
        all_data = []
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=365*5)).strftime('%Y-%m-%d')
        
        for name, symbol in indices.items():
            df = self.fetch_data(symbol, start_date, end_date)
            if not df.empty:
                df = df[['date', 'close']].rename(columns={'close': name})
                all_data.append(df)
        
        if all_data:
            result = all_data[0]
            for df in all_data[1:]:
                result = pd.merge(result, df, on='date', how='outer')
            return result
        
        return pd.DataFrame()
