"""
Core module for Government Scheme Assistant 2.0
Provides base classes, utilities, and configuration management
"""

from .config_manager import ConfigManager
from .logger import Logger
from .exceptions import *

__version__ = "2.0.0"
__all__ = ["ConfigManager", "Logger"]
