"""
Configuration Manager for Government Scheme Assistant 2.0
Handles YAML configuration loading, validation, and runtime access
Follows Singleton pattern for consistency across modules
"""

import os
import yaml
import logging
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
from .exceptions import ConfigurationError


@dataclass
class EmbeddingConfig:
    """Embedding model configuration"""
    primary_model: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = 32
    max_sequence_length: int = 512
    normalize_embeddings: bool = True
    device: str = "cuda"


@dataclass
class VectorDBConfig:
    """Vector database configuration"""
    backend: str = "faiss"
    persist_path: str = "./data/faiss_index"
    metric: str = "L2"


@dataclass
class RAGConfig:
    """RAG pipeline configuration"""
    enable_context_compression: bool = True
    enable_result_caching: bool = True
    max_context_tokens: int = 3000
    enable_hallucination_check: bool = True


class ConfigManager:
    """
    Singleton configuration manager
    
    Purpose:
        - Load and validate YAML configuration
        - Provide type-safe access to configuration values
        - Support runtime configuration updates
        - Enable environment variable overrides
    
    Design Principles:
        - Singleton pattern for single instance
        - Type-safe dataclass usage
        - Clear separation of concerns
        - Extensible for new configuration sections
    """
    
    _instance: Optional['ConfigManager'] = None
    
    def __new__(cls, config_path: Optional[str] = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize ConfigManager
        
        Args:
            config_path: Path to YAML configuration file.
                        If None, uses default ./configs/config.yaml
        """
        if self._initialized:
            return
        
        self.logger = logging.getLogger(__name__)
        
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "..",
                "..",
                "configs",
                "config.yaml"
            )
        
        self.config_path = Path(config_path)
        self._config: Dict[str, Any] = {}
        
        self._load_config()
        self._apply_env_overrides()
        self._initialized = True
    
    def _load_config(self) -> None:
        """Load YAML configuration file"""
        try:
            if not self.config_path.exists():
                raise ConfigurationError(
                    f"Configuration file not found: {self.config_path}"
                )
            
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self._config = yaml.safe_load(f)
                
            if not self._config:
                raise ConfigurationError(
                    "Configuration file is empty or invalid"
                )
            
            self.logger.info(f"Configuration loaded from {self.config_path}")
            
        except yaml.YAMLError as e:
            raise ConfigurationError(f"Invalid YAML configuration: {e}")
    
    def _apply_env_overrides(self) -> None:
        """Apply environment variable overrides"""
        # Override primary embedding model
        if os.getenv("EMBEDDING_MODEL"):
            self._config["embeddings"]["primary_model"] = os.getenv("EMBEDDING_MODEL")
        
        # Override vector DB backend
        if os.getenv("VECTOR_DB_BACKEND"):
            self._config["vector_db"]["backend"] = os.getenv("VECTOR_DB_BACKEND")
        
        # Override LLM model
        if os.getenv("LLM_MODEL"):
            self._config["llm"]["primary_model"] = os.getenv("LLM_MODEL")
        
        # Override environment
        if os.getenv("ENVIRONMENT"):
            self._config["deployment"]["environment"] = os.getenv("ENVIRONMENT")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by dot-notation key
        
        Args:
            key: Dot-notation key (e.g., "embeddings.primary_model")
            default: Default value if key not found
        
        Returns:
            Configuration value or default
        """
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        
        return value
    
    def get_embeddings_config(self) -> EmbeddingConfig:
        """Get embeddings configuration"""
        cfg = self._config.get("embeddings", {})
        return EmbeddingConfig(
            primary_model=cfg.get("primary_model", "BAAI/bge-small-en-v1.5"),
            batch_size=cfg.get("batch_size", 32),
            max_sequence_length=cfg.get("max_sequence_length", 512),
            normalize_embeddings=cfg.get("normalize_embeddings", True),
            device=cfg.get("device", "cuda")
        )
    
    def get_vector_db_config(self) -> VectorDBConfig:
        """Get vector database configuration"""
        cfg = self._config.get("vector_db", {})
        faiss_cfg = cfg.get("faiss", {})
        return VectorDBConfig(
            backend=cfg.get("backend", "faiss"),
            persist_path=faiss_cfg.get("persist_path", "./data/faiss_index"),
            metric=faiss_cfg.get("metric", "L2")
        )
    
    def get_rag_config(self) -> RAGConfig:
        """Get RAG configuration"""
        cfg = self._config.get("rag", {})
        return RAGConfig(
            enable_context_compression=cfg.get("enable_context_compression", True),
            enable_result_caching=cfg.get("enable_result_caching", True),
            max_context_tokens=cfg.get("max_context_tokens", 3000),
            enable_hallucination_check=cfg.get("enable_hallucination_check", True)
        )
    
    def reload(self) -> None:
        """Reload configuration from file"""
        self._load_config()
        self._apply_env_overrides()
        self.logger.info("Configuration reloaded")
    
    def to_dict(self) -> Dict[str, Any]:
        """Get complete configuration as dictionary"""
        return self._config.copy()


def get_config_manager() -> ConfigManager:
    """
    Get or create ConfigManager singleton
    
    Returns:
        ConfigManager instance
    """
    return ConfigManager()
