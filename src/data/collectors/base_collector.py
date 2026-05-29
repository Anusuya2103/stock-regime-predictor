"""
Base collector class for all data sources.
Provides common functionality for data collection and caching.
"""

import os
import pickle
import hashlib
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List, Union
from pathlib import Path
import pandas as pd
from loguru import logger

class BaseCollector(ABC):
    """Abstract base class for data collectors"""
    
    def __init__(self, cache_dir: str = "data/raw", cache_duration_hours: int = 24):
        """
        Initialize base collector
        
        Args:
            cache_dir: Directory to store cached data
            cache_duration_hours: How long to keep cached data before refreshing
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_duration = timedelta(hours=cache_duration_hours)
        
    def _get_cache_key(self, **kwargs) -> str:
        """Generate cache key from parameters"""
        key_str = "_".join(f"{k}_{v}" for k, v in sorted(kwargs.items()))
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def _get_cache_path(self, cache_key: str) -> Path:
        """Get cache file path"""
        return self.cache_dir / f"{self.__class__.__name__}_{cache_key}.pkl"
    
    def _load_from_cache(self, cache_key: str) -> Optional[pd.DataFrame]:
        """Load data from cache if valid"""
        cache_path = self._get_cache_path(cache_key)
        
        if cache_path.exists():
            # Check if cache is still valid
            cache_age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
            if cache_age < self.cache_duration:
                try:
                    with open(cache_path, 'rb') as f:
                        logger.info(f"Loading data from cache: {cache_path}")
                        return pickle.load(f)
                except Exception as e:
                    logger.warning(f"Failed to load cache: {e}")
        
        return None
    
    def _save_to_cache(self, data: pd.DataFrame, cache_key: str):
        """Save data to cache"""
        cache_path = self._get_cache_path(cache_key)
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(data, f)
            logger.info(f"Saved data to cache: {cache_path}")
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")
    
    @abstractmethod
    def fetch_data(self, **kwargs) -> pd.DataFrame:
        """Fetch data from source"""
        pass
    
    def get_data(self, use_cache: bool = True, **kwargs) -> pd.DataFrame:
        """
        Get data with caching
        
        Args:
            use_cache: Whether to use cached data
            **kwargs: Parameters for fetch_data
            
        Returns:
            DataFrame with collected data
        """
        cache_key = self._get_cache_key(**kwargs)
        
        if use_cache:
            cached_data = self._load_from_cache(cache_key)
            if cached_data is not None:
                return cached_data
        
        logger.info(f"Fetching fresh data with params: {kwargs}")
        data = self.fetch_data(**kwargs)
        
        if use_cache and data is not None and not data.empty:
            self._save_to_cache(data, cache_key)
        
        return data
