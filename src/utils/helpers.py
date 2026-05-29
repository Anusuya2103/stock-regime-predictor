"""
Helper utility functions for the project
"""

import os
import sys
import json
import yaml
import pickle
import hashlib
from pathlib import Path
from typing import Union, List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from loguru import logger

def get_project_root() -> Path:
    """
    Get the project root directory
    
    Returns:
        Path to project root
    """
    return Path(__file__).parent.parent.parent

def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if it doesn't
    
    Args:
        path: Directory path
        
    Returns:
        Path object of the directory
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def save_json(data: Dict[str, Any], filepath: Union[str, Path], indent: int = 2) -> None:
    """
    Save data to JSON file
    
    Args:
        data: Dictionary to save
        filepath: Path to save file
        indent: JSON indentation
    """
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=indent, default=str)
    
    logger.debug(f"Saved JSON to {filepath}")

def load_json(filepath: Union[str, Path]) -> Dict[str, Any]:
    """
    Load JSON file
    
    Args:
        filepath: Path to JSON file
        
    Returns:
        Loaded dictionary
    """
    filepath = Path(filepath)
    
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    logger.debug(f"Loaded JSON from {filepath}")
    return data

def save_yaml(data: Dict[str, Any], filepath: Union[str, Path]) -> None:
    """
    Save data to YAML file
    
    Args:
        data: Dictionary to save
        filepath: Path to save file
    """
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    
    with open(filepath, 'w') as f:
        yaml.dump(data, f, default_flow_style=False)
    
    logger.debug(f"Saved YAML to {filepath}")

def load_yaml(filepath: Union[str, Path]) -> Dict[str, Any]:
    """
    Load YAML file
    
    Args:
        filepath: Path to YAML file
        
    Returns:
        Loaded dictionary
    """
    filepath = Path(filepath)
    
    with open(filepath, 'r') as f:
        data = yaml.safe_load(f)
    
    logger.debug(f"Loaded YAML from {filepath}")
    return data

def save_pickle(data: Any, filepath: Union[str, Path]) -> None:
    """
    Save data to pickle file
    
    Args:
        data: Object to save
        filepath: Path to save file
    """
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    
    logger.debug(f"Saved pickle to {filepath}")

def load_pickle(filepath: Union[str, Path]) -> Any:
    """
    Load pickle file
    
    Args:
        filepath: Path to pickle file
        
    Returns:
        Loaded object
    """
    filepath = Path(filepath)
    
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    
    logger.debug(f"Loaded pickle from {filepath}")
    return data

def get_file_hash(filepath: Union[str, Path]) -> str:
    """
    Get MD5 hash of file
    
    Args:
        filepath: Path to file
        
    Returns:
        MD5 hash string
    """
    filepath = Path(filepath)
    hash_md5 = hashlib.md5()
    
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    
    return hash_md5.hexdigest()

def format_number(num: float, precision: int = 2) -> str:
    """
    Format number with commas and precision
    
    Args:
        num: Number to format
        precision: Decimal precision
        
    Returns:
        Formatted string
    """
    return f"{num:,.{precision}f}"

def format_percentage(num: float, precision: int = 2) -> str:
    """
    Format number as percentage
    
    Args:
        num: Number to format (0.15 -> 15%)
        precision: Decimal precision
        
    Returns:
        Formatted percentage string
    """
    return f"{num * 100:.{precision}f}%"

def calculate_time_difference(start: datetime, end: datetime) -> str:
    """
    Calculate human-readable time difference
    
    Args:
        start: Start datetime
        end: End datetime
        
    Returns:
        Formatted time difference string
    """
    diff = end - start
    
    if diff.days > 0:
        return f"{diff.days}d {diff.seconds//3600}h"
    elif diff.seconds > 3600:
        return f"{diff.seconds//3600}h {(diff.seconds%3600)//60}m"
    elif diff.seconds > 60:
        return f"{diff.seconds//60}m {diff.seconds%60}s"
    else:
        return f"{diff.seconds}s"

def create_timestamp() -> str:
    """
    Create timestamp string for file naming
    
    Returns:
        Formatted timestamp string
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def flatten_dict(d: Dict[str, Any], parent_key: str = '', sep: str = '.') -> Dict[str, Any]:
    """
    Flatten nested dictionary
    
    Args:
        d: Dictionary to flatten
        parent_key: Parent key for recursion
        sep: Separator for nested keys
        
    Returns:
        Flattened dictionary
    """
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)

def unflatten_dict(d: Dict[str, Any], sep: str = '.') -> Dict[str, Any]:
    """
    Unflatten dictionary with dot notation
    
    Args:
        d: Flattened dictionary
        sep: Separator used in keys
        
    Returns:
        Nested dictionary
    """
    result = {}
    for key, value in d.items():
        parts = key.split(sep)
        target = result
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
    return result

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safe division to avoid division by zero
    
    Args:
        numerator: Numerator
        denominator: Denominator
        default: Default value if denominator is zero
        
    Returns:
        Division result or default
    """
    if denominator == 0:
        return default
    return numerator / denominator

def rolling_window(arr: np.ndarray, window_size: int) -> np.ndarray:
    """
    Create rolling window view of array
    
    Args:
        arr: Input array
        window_size: Size of window
        
    Returns:
        Array with rolling windows
    """
    shape = (arr.size - window_size + 1, window_size)
    strides = (arr.strides[0], arr.strides[0])
    return np.lib.stride_tricks.as_strided(arr, shape=shape, strides=strides)

def calculate_rolling_stats(data: np.ndarray, window: int) -> Dict[str, np.ndarray]:
    """
    Calculate rolling statistics
    
    Args:
        data: Input array
        window: Rolling window size
        
    Returns:
        Dictionary with rolling statistics
    """
    if len(data) < window:
        return {
            'mean': np.full(len(data), np.nan),
            'std': np.full(len(data), np.nan),
            'min': np.full(len(data), np.nan),
            'max': np.full(len(data), np.nan)
        }
    
    rolling_data = rolling_window(data, window)
    
    return {
        'mean': np.concatenate([np.full(window-1, np.nan), np.mean(rolling_data, axis=1)]),
        'std': np.concatenate([np.full(window-1, np.nan), np.std(rolling_data, axis=1)]),
        'min': np.concatenate([np.full(window-1, np.nan), np.min(rolling_data, axis=1)]),
        'max': np.concatenate([np.full(window-1, np.nan), np.max(rolling_data, axis=1)])
    }

def get_memory_usage() -> Dict[str, float]:
    """
    Get current memory usage
    
    Returns:
        Dictionary with memory usage in MB
    """
    import psutil
    process = psutil.Process()
    memory_info = process.memory_info()
    
    return {
        'rss': memory_info.rss / 1024 / 1024,
        'vms': memory_info.vms / 1024 / 1024
    }

def chunk_list(lst: List[Any], chunk_size: int) -> List[List[Any]]:
    """
    Split list into chunks
    
    Args:
        lst: List to split
        chunk_size: Size of each chunk
        
    Returns:
        List of chunks
    """
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]

def retry(func, max_retries: int = 3, delay: int = 1, backoff: int = 2):
    """
    Retry decorator for functions that may fail
    
    Args:
        func: Function to retry
        max_retries: Maximum number of retries
        delay: Initial delay in seconds
        backoff: Backoff multiplier
        
    Returns:
        Wrapped function
    """
    import time
    from functools import wraps
    
    @wraps(func)
    def wrapper(*args, **kwargs):
        current_delay = delay
        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if attempt == max_retries - 1:
                    raise
                logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {current_delay}s...")
                time.sleep(current_delay)
                current_delay *= backoff
    return wrapper
