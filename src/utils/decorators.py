"""Decorator utilities for the project."""

import time
import functools
from typing import Callable, Any, Optional
from loguru import logger


def timer(func: Callable) -> Callable:
    """Decorator to measure function execution time.
    
    Args:
        func: Function to measure
        
    Returns:
        Wrapped function
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        elapsed = end_time - start_time
        
        logger.debug(f"{func.__name__} took {elapsed:.4f} seconds")
        return result
    
    return wrapper


def log_calls(logger_instance: Optional[logger] = None):
    """Decorator to log function calls with arguments and return values.
    
    Args:
        logger_instance: Optional logger instance to use
        
    Returns:
        Decorator function
    """
    def decorator(func: Callable) -> Callable:
        log = logger_instance or logger
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            log.debug(f"Calling {func.__name__} with args={args[:3] if len(args) > 3 else args}, kwargs={kwargs}")
            try:
                result = func(*args, **kwargs)
                log.debug(f"{func.__name__} returned {type(result).__name__}")
                return result
            except Exception as e:
                log.error(f"{func.__name__} raised {type(e).__name__}: {e}")
                raise
        
        return wrapper
    return decorator


def retry(max_attempts: int = 3, delay: float = 1.0, backoff: float = 2.0):
    """Decorator to retry a function on failure.
    
    Args:
        max_attempts: Maximum number of attempts
        delay: Initial delay between retries in seconds
        backoff: Multiplier for delay after each attempt
        
    Returns:
        Decorator function
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            current_delay = delay
            last_exception = None
            
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_attempts - 1:
                        logger.warning(
                            f"{func.__name__} failed (attempt {attempt + 1}/{max_attempts}): {e}. "
                            f"Retrying in {current_delay:.1f}s..."
                        )
                        time.sleep(current_delay)
                        current_delay *= backoff
                    else:
                        logger.error(f"{func.__name__} failed after {max_attempts} attempts")
            
            raise last_exception
        
        return wrapper
    return decorator


def validate_inputs(**validators):
    """Decorator to validate function inputs.
    
    Args:
        **validators: Dictionary of parameter names to validator functions
        
    Returns:
        Decorator function
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            # Get function signature
            import inspect
            sig = inspect.signature(func)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            
            # Validate each parameter
            for param_name, validator in validators.items():
                if param_name in bound.arguments:
                    value = bound.arguments[param_name]
                    if not validator(value):
                        raise ValueError(
                            f"Validation failed for parameter '{param_name}' "
                            f"with value: {value}"
                        )
            
            return func(*args, **kwargs)
        
        return wrapper
    return decorator


def cache_result(max_size: int = 128):
    """Decorator to cache function results.
    
    Args:
        max_size: Maximum cache size
        
    Returns:
        Decorator function
    """
    def decorator(func: Callable) -> Callable:
        cache = {}
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            # Create cache key from args and kwargs
            key = str(args) + str(sorted(kwargs.items()))
            
            if key not in cache:
                if len(cache) >= max_size:
                    # Remove oldest entry
                    cache.pop(next(iter(cache)))
                cache[key] = func(*args, **kwargs)
            
            return cache[key]
        
        # Add cache clearing method
        wrapper.clear_cache = lambda: cache.clear()
        return wrapper
    
    return decorator


def deprecated(message: str = "This function is deprecated"):
    """Decorator to mark functions as deprecated.
    
    Args:
        message: Deprecation message
        
    Returns:
        Decorator function
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            logger.warning(f"DEPRECATED: {func.__name__} - {message}")
            return func(*args, **kwargs)
        
        return wrapper
    
    return decorator


def requires_gpu(func: Callable) -> Callable:
    """Decorator to ensure function runs on GPU.
    
    Args:
        func: Function to wrap
        
    Returns:
        Wrapped function
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(f"{func.__name__} requires CUDA but no GPU is available")
        return func(*args, **kwargs)
    
    return wrapper