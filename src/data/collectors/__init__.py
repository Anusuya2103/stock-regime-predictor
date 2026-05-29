"""
Data collectors module
"""

from .base_collector import BaseCollector
from .stock_collector import StockCollector
from .news_collector import NewsCollector

__all__ = [
    'BaseCollector',
    'StockCollector',
    'NewsCollector'
]
