"""
Logger module for Government Scheme Assistant 2.0
Provides structured logging with file and console output
"""

import logging
import logging.handlers
from pathlib import Path
from typing import Optional
from datetime import datetime


class Logger:
    """
    Centralized logger with file and console handlers
    
    Features:
        - Console and file logging
        - Structured format with timestamps
        - Different log levels
        - Automatic log rotation
    """
    
    _instance: Optional['Logger'] = None
    _loggers = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(
        self,
        log_dir: str = "./logs",
        log_level: str = "INFO"
    ):
        """
        Initialize logger
        
        Args:
            log_dir: Directory for log files
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_level = getattr(logging, log_level.upper())
    
    @staticmethod
    def get_logger(name: str, log_dir: str = "./logs") -> logging.Logger:
        """
        Get or create logger for a module
        
        Args:
            name: Logger name (typically __name__)
            log_dir: Directory for log files
        
        Returns:
            Logger instance
        """
        if name in Logger._loggers:
            return Logger._loggers[name]
        
        logger = logging.getLogger(name)
        logger.setLevel(logging.DEBUG)
        
        # Remove existing handlers to avoid duplicates
        logger.handlers.clear()
        
        # Create formatters
        console_format = logging.Formatter(
            fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        file_format = logging.Formatter(
            fmt='%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(console_format)
        logger.addHandler(console_handler)
        
        # File handler with rotation
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        log_file = log_dir / f"{name}_{datetime.now().strftime('%Y%m%d')}.log"
        
        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=10
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
        
        Logger._loggers[name] = logger
        return logger


def get_logger(name: str) -> logging.Logger:
    """
    Convenience function to get logger
    
    Args:
        name: Logger name (typically __name__)
    
    Returns:
        Logger instance
    """
    return Logger.get_logger(name)
