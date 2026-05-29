"""
Logging configuration for the project
"""

import sys
import logging
from pathlib import Path
from loguru import logger
from typing import Optional

class InterceptHandler(logging.Handler):
    """
    Intercept standard logging messages and redirect to loguru
    """
    
    def emit(self, record: logging.LogRecord) -> None:
        # Get corresponding Loguru level if it exists
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
            
        # Find caller from where the logged message originated
        frame, depth = sys._getframe(6), 6
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1
            
        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )

def setup_logger(
    log_level: str = "INFO",
    log_file: Optional[str] = "logs/project.log",
    rotation: str = "1 day",
    retention: str = "30 days",
    compression: str = "zip"
) -> None:
    """
    Setup logger configuration
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Path to log file (None for no file logging)
        rotation: When to rotate log file
        retention: How long to keep logs
        compression: Compression format for old logs
    """
    # Remove default handler
    logger.remove()
    
    # Add console handler
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=log_level,
        colorize=True
    )
    
    # Add file handler if specified
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.add(
            log_path,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            level=log_level,
            rotation=rotation,
            retention=retention,
            compression=compression
        )
    
    # Intercept standard logging
    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
    
    logger.info(f"Logger initialized with level {log_level}")

def get_logger(name: Optional[str] = None) -> logger:
    """
    Get a logger instance
    
    Args:
        name: Name for the logger (optional)
        
    Returns:
        Loguru logger instance
    """
    if name:
        return logger.bind(name=name)
    return logger
