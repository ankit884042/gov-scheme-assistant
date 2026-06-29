"""
Embedding Abstraction Layer for Government Scheme Assistant 2.0
Supports multiple embedding models with benchmarking
"""

from typing import List, Dict, Optional, Tuple
from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
import numpy as np

import torch
from sentence_transformers import SentenceTransformer

from ..core.logger import get_logger
from ..core.exceptions import EmbeddingError


@dataclass
class EmbeddingMetrics:
    """Embedding generation metrics"""
    model_name: str
    total_texts: int
    total_time_seconds: float
    avg_time_per_text: float
    throughput_texts_per_second: float
    embedding_dimension: int
    device: str


class BaseEmbedder(ABC):
    """Abstract base class for embedding models"""
    
    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for texts"""
        pass
    
    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a query (often with query-specific prompts)"""
        pass
    
    @abstractmethod
    def get_dimension(self) -> int:
        """Get embedding dimension"""
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict:
        """Get model information"""
        pass


class SentenceTransformerEmbedder(BaseEmbedder):
    """
    Embedder using SentenceTransformers
    
    Purpose:
        - Support multiple pre-trained models
        - Efficient batch processing
        - Query-specific embeddings for BGE models
    
    Design:
        - Lazy loading of models
        - Device management (GPU/CPU)
        - Batch processing with dynamic sizing
    """
    
    def __init__(self,
                 model_name: str = "BAAI/bge-small-en-v1.5",
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 batch_size: int = 32,
                 normalize: bool = True):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.normalize = normalize
        self.logger = get_logger(__name__)
        
        self._model = None
        self._load_model()
    
    def _load_model(self) -> None:
        """Lazy load the model"""
        try:
            self.logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            self._model.to(self.device)
            self.logger.info(
                f"Model loaded successfully on device: {self.device}"
            )
        except Exception as e:
            raise EmbeddingError(f"Failed to load embedding model: {e}")
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for texts
        
        Args:
            texts: List of texts to embed
        
        Returns:
            Numpy array of embeddings
        """
        try:
            embeddings = self._model.encode(
                texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                show_progress_bar=len(texts) > 32,
                device=self.device
            )
            
            if self.normalize:
                embeddings = self._normalize(embeddings)
            
            return embeddings
            
        except Exception as e:
            raise EmbeddingError(f"Failed to generate embeddings: {e}")
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for query
        
        Some models like BGE benefit from task-specific prompts
        
        Args:
            query: Query text
        
        Returns:
            Query embedding
        """
        # For BGE models, add query prompt
        if "bge" in self.model_name.lower():
            query = f"Represent this sentence for searching relevant passages: {query}"
        
        embedding = self._model.encode(
            [query],
            convert_to_numpy=True,
            device=self.device
        )[0]
        
        if self.normalize:
            embedding = self._normalize(embedding.reshape(1, -1))[0]
        
        return embedding
    
    @staticmethod
    def _normalize(embeddings: np.ndarray) -> np.ndarray:
        """L2 normalize embeddings"""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / (norms + 1e-8)
    
    def get_dimension(self) -> int:
        """Get embedding dimension"""
        if self._model is None:
            self._load_model()
        return self._model.get_sentence_embedding_dimension()
    
    def get_model_info(self) -> Dict:
        """Get model information"""
        return {
            "name": self.model_name,
            "dimension": self.get_dimension(),
            "device": self.device,
            "normalize": self.normalize
        }


class EmbeddingBenchmark:
    """
    Benchmark multiple embedding models
    
    Purpose:
        - Compare different embedding models
        - Measure latency and throughput
        - Evaluate embedding quality (requires reference data)
    """
    
    def __init__(self, logger=None):
        self.logger = logger or get_logger(__name__)
        self.results = []
    
    def benchmark_latency(self,
                         embedder: BaseEmbedder,
                         texts: List[str],
                         num_runs: int = 3) -> EmbeddingMetrics:
        """
        Benchmark embedding generation latency
        
        Args:
            embedder: Embedder instance
            texts: Texts to embed
            num_runs: Number of runs for averaging
        
        Returns:
            EmbeddingMetrics
        """
        times = []
        
        for _ in range(num_runs):
            start = time.time()
            embedder.embed(texts)
            elapsed = time.time() - start
            times.append(elapsed)
        
        avg_time = np.mean(times)
        total_time = sum(times)
        throughput = len(texts) * num_runs / total_time
        
        metrics = EmbeddingMetrics(
            model_name=embedder.model_name if hasattr(embedder, 'model_name') else "Unknown",
            total_texts=len(texts) * num_runs,
            total_time_seconds=total_time,
            avg_time_per_text=avg_time / len(texts),
            throughput_texts_per_second=throughput,
            embedding_dimension=embedder.get_dimension(),
            device=embedder.device if hasattr(embedder, 'device') else "Unknown"
        )
        
        self.results.append(metrics)
        return metrics
    
    def get_comparison_table(self) -> str:
        """Get benchmark results as formatted table"""
        if not self.results:
            return "No benchmarks run yet"
        
        lines = [
            "=" * 100,
            f"{'Model':<35} {'Dim':<8} {'Lat(ms)':<12} {'Throughput':<15} {'Device':<10}",
            "=" * 100
        ]
        
        for metric in self.results:
            lines.append(
                f"{metric.model_name:<35} "
                f"{metric.embedding_dimension:<8} "
                f"{metric.avg_time_per_text*1000:<12.2f} "
                f"{metric.throughput_texts_per_second:<15.1f} "
                f"{metric.device:<10}"
            )
        
        lines.append("=" * 100)
        return "\n".join(lines)


class EmbeddingManager:
    """
    Centralized embedding management
    
    Purpose:
        - Factory for creating embedders
        - Caching of embedding results
        - Model switching
    
    Features:
        - Lazy model loading
        - Simple model switching
        - Consistent interface
    """
    
    def __init__(self):
        self.logger = get_logger(__name__)
        self._embedders: Dict[str, BaseEmbedder] = {}
        self._current_embedder = None
        self._cache: Dict[str, np.ndarray] = {}
    
    def create_embedder(self,
                       model_name: str,
                       device: str = "auto") -> BaseEmbedder:
        """
        Create an embedder instance
        
        Args:
            model_name: Model identifier
            device: Device to use ("cuda", "cpu", or "auto")
        
        Returns:
            Embedder instance
        """
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        if model_name not in self._embedders:
            embedder = SentenceTransformerEmbedder(
                model_name=model_name,
                device=device
            )
            self._embedders[model_name] = embedder
            self.logger.info(f"Created embedder for {model_name}")
        
        return self._embedders[model_name]
    
    def set_current_embedder(self, model_name: str) -> None:
        """Set current embedder"""
        if model_name not in self._embedders:
            self.create_embedder(model_name)
        
        self._current_embedder = self._embedders[model_name]
        self.logger.info(f"Current embedder set to {model_name}")
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed texts using current embedder"""
        if self._current_embedder is None:
            raise EmbeddingError("No embedder set")
        
        return self._current_embedder.embed(texts)
    
    def embed_query(self, query: str) -> np.ndarray:
        """Embed query using current embedder"""
        if self._current_embedder is None:
            raise EmbeddingError("No embedder set")
        
        return self._current_embedder.embed_query(query)
    
    def get_current_model_name(self) -> str:
        """Get current model name"""
        if self._current_embedder is None:
            return None
        return self._current_embedder.model_name if hasattr(self._current_embedder, 'model_name') else "Unknown"
    
    def clear_cache(self) -> None:
        """Clear embedding cache"""
        self._cache.clear()
        self.logger.info("Embedding cache cleared")
