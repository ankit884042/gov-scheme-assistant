"""
Vector Database Abstraction Layer for Government Scheme Assistant 2.0
Support for FAISS, ChromaDB, and Qdrant
"""

from typing import List, Dict, Optional, Tuple, Any
from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np
import pickle
from pathlib import Path

from ..core.logger import get_logger
from ..core.exceptions import VectorDBError


@dataclass
class SearchResult:
    """Single search result"""
    chunk_id: str
    content: str
    score: float
    metadata: Dict


class BaseVectorDB(ABC):
    """Abstract base class for vector databases"""
    
    @abstractmethod
    def add(self, ids: List[str], embeddings: np.ndarray, metadata: List[Dict]) -> None:
        """Add embeddings to database"""
        pass
    
    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        """Search for similar embeddings"""
        pass
    
    @abstractmethod
    def get_by_id(self, chunk_id: str) -> Optional[SearchResult]:
        """Retrieve specific chunk"""
        pass
    
    @abstractmethod
    def delete(self, chunk_ids: List[str]) -> None:
        """Delete chunks"""
        pass
    
    @abstractmethod
    def save(self) -> None:
        """Persist database"""
        pass
    
    @abstractmethod
    def load(self) -> None:
        """Load database"""
        pass


class FAISSVectorDB(BaseVectorDB):
    """
    FAISS Vector Database Backend
    
    Purpose:
        - Efficient similarity search
        - Memory-efficient indexing
        - Support for large-scale databases
    
    Advantages:
        - Fast on CPU (especially with GPU support)
        - Good for million-scale datasets
        - Well-tested and stable
    """
    
    def __init__(self,
                 embedding_dim: int,
                 persist_path: str = "./data/faiss_index",
                 index_type: str = "IVF_FLAT",
                 nlist: int = 100):
        self.embedding_dim = embedding_dim
        self.persist_path = Path(persist_path)
        self.persist_path.mkdir(parents=True, exist_ok=True)
        self.index_type = index_type
        self.nlist = nlist
        self.logger = get_logger(__name__)
        
        self._index = None
        self._metadata: Dict[str, Dict] = {}
        self._id_to_vector_index: Dict[str, int] = {}
        
        self._initialize_index()
    
    def _initialize_index(self) -> None:
        """Initialize FAISS index"""
        try:
            import faiss
            
            if self.index_type == "IVF_FLAT":
                quantizer = faiss.IndexFlatL2(self.embedding_dim)
                self._index = faiss.IndexIVFFlat(
                    quantizer,
                    self.embedding_dim,
                    self.nlist
                )
            elif self.index_type == "HNSW":
                self._index = faiss.IndexHNSWFlat(self.embedding_dim, 32)
            else:
                self._index = faiss.IndexFlatL2(self.embedding_dim)
            
            self.logger.info(f"Initialized FAISS index: {self.index_type}")
            
        except ImportError:
            raise VectorDBError("FAISS not installed. Install with: pip install faiss-cpu or faiss-gpu")
    
    def add(self, ids: List[str], embeddings: np.ndarray, metadata: List[Dict]) -> None:
        """Add embeddings to index"""
        try:
            import faiss
            
            if embeddings.shape[0] != len(ids):
                raise VectorDBError("Number of embeddings must match number of IDs")
            
            # Convert embeddings to float32
            embeddings = embeddings.astype(np.float32)
            
            # Add to index
            start_idx = self._index.ntotal
            
            if self.index_type == "IVF_FLAT" and not self._index.is_trained:
                if embeddings.shape[0] < self.nlist:
                    self.logger.warning(
                        "Falling back to FLAT FAISS index: %s vectors is fewer than nlist=%s",
                        embeddings.shape[0],
                        self.nlist
                    )
                    self._index = faiss.IndexFlatL2(self.embedding_dim)
                    self.index_type = "FLAT"
                else:
                    self._index.train(embeddings)
            
            self._index.add(embeddings)
            
            # Store metadata
            for i, chunk_id in enumerate(ids):
                self._id_to_vector_index[chunk_id] = start_idx + i
                self._metadata[chunk_id] = metadata[i]
            
            self.logger.info(f"Added {len(ids)} embeddings to FAISS index")
            
        except Exception as e:
            raise VectorDBError(f"Failed to add embeddings: {e}")
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        """Search for similar embeddings"""
        try:
            if self._index.ntotal == 0:
                return []
            
            # Convert query to float32
            query_embedding = query_embedding.astype(np.float32)
            
            if len(query_embedding.shape) == 1:
                query_embedding = query_embedding.reshape(1, -1)
            
            # Search
            distances, indices = self._index.search(query_embedding, min(top_k, self._index.ntotal))
            
            results = []
            
            # Build reverse mapping
            vector_idx_to_id = {v: k for k, v in self._id_to_vector_index.items()}
            
            for dist, idx in zip(distances[0], indices[0]):
                if idx == -1:  # Invalid result
                    continue
                
                chunk_id = vector_idx_to_id.get(idx)
                if chunk_id and chunk_id in self._metadata:
                    metadata = self._metadata[chunk_id]
                    results.append(SearchResult(
                        chunk_id=chunk_id,
                        content=metadata.get("content", ""),
                        score=float(1 / (1 + dist)),  # Convert distance to similarity
                        metadata=metadata
                    ))
            
            return results
            
        except Exception as e:
            raise VectorDBError(f"Search failed: {e}")
    
    def get_by_id(self, chunk_id: str) -> Optional[SearchResult]:
        """Retrieve specific chunk"""
        if chunk_id not in self._metadata:
            return None
        
        metadata = self._metadata[chunk_id]
        return SearchResult(
            chunk_id=chunk_id,
            content=metadata.get("content", ""),
            score=1.0,
            metadata=metadata
        )
    
    def delete(self, chunk_ids: List[str]) -> None:
        """Delete chunks (not efficiently supported in FAISS)"""
        # Mark as deleted in metadata
        for chunk_id in chunk_ids:
            if chunk_id in self._metadata:
                self._metadata[chunk_id]["deleted"] = True
        
        self.logger.warning("FAISS doesn't support efficient deletion. Marked as deleted.")
    
    def save(self) -> None:
        """Persist index to disk"""
        try:
            import faiss
            
            index_path = self.persist_path / "index.faiss"
            metadata_path = self.persist_path / "metadata.pkl"
            
            faiss.write_index(self._index, str(index_path))
            
            with open(metadata_path, 'wb') as f:
                pickle.dump({
                    'metadata': self._metadata,
                    'id_to_vector_index': self._id_to_vector_index
                }, f)
            
            self.logger.info(f"Index saved to {self.persist_path}")
            
        except Exception as e:
            raise VectorDBError(f"Failed to save index: {e}")
    
    def load(self) -> None:
        """Load index from disk"""
        try:
            import faiss
            
            index_path = self.persist_path / "index.faiss"
            metadata_path = self.persist_path / "metadata.pkl"
            
            if index_path.exists():
                self._index = faiss.read_index(str(index_path))
            
            if metadata_path.exists():
                with open(metadata_path, 'rb') as f:
                    data = pickle.load(f)
                    self._metadata = data['metadata']
                    self._id_to_vector_index = data['id_to_vector_index']
            
            self.logger.info(f"Index loaded from {self.persist_path}")
            
        except Exception as e:
            raise VectorDBError(f"Failed to load index: {e}")


class VectorDBManager:
    """
    Manager for vector database operations
    
    Purpose:
        - Abstract away database backend
        - Support backend switching
        - Handle batch operations
    
    Design:
        - Factory pattern for database creation
        - Simple switching between backends
    """
    
    def __init__(self, backend: str = "faiss", embedding_dim: int = 384):
        self.backend = backend
        self.embedding_dim = embedding_dim
        self.logger = get_logger(__name__)
        
        self._db: Optional[BaseVectorDB] = None
        self._initialize_db()
    
    def _initialize_db(self) -> None:
        """Initialize vector database"""
        if self.backend == "faiss":
            self._db = FAISSVectorDB(embedding_dim=self.embedding_dim)
        elif self.backend == "chroma":
            raise NotImplementedError("ChromaDB backend coming soon")
        elif self.backend == "qdrant":
            raise NotImplementedError("Qdrant backend coming soon")
        else:
            raise VectorDBError(f"Unknown backend: {self.backend}")
    
    def add(self,
            ids: List[str],
            embeddings: np.ndarray,
            metadata: List[Dict],
            auto_save: bool = False) -> None:
        """Add embeddings"""
        self._db.add(ids, embeddings, metadata)
        
        if auto_save:
            self._db.save()
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        """Search embeddings"""
        return self._db.search(query_embedding, top_k)
    
    def get_by_id(self, chunk_id: str) -> Optional[SearchResult]:
        """Get specific chunk"""
        return self._db.get_by_id(chunk_id)
    
    def delete(self, chunk_ids: List[str]) -> None:
        """Delete chunks"""
        self._db.delete(chunk_ids)
    
    def save(self) -> None:
        """Save database"""
        self._db.save()
    
    def load(self) -> None:
        """Load database"""
        self._db.load()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics"""
        return {
            "backend": self.backend,
            "total_embeddings": self._db._index.ntotal if hasattr(self._db._index, 'ntotal') else 0,
            "total_metadata": len(self._db._metadata),
            "embedding_dim": self.embedding_dim
        }
