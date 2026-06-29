"""
Basic unit tests for Government Scheme Assistant 2.0
Demonstrates testing best practices
"""

import pytest
from pathlib import Path
import tempfile
import numpy as np

from src.core.config_manager import ConfigManager
from src.pdf_processing.chunking import (
    FixedWindowChunker, SemanticChunker, Chunk
)
from src.embeddings import SentenceTransformerEmbedder
from src.vector_db import FAISSVectorDB
from src.retrieval import BM25Retriever


class TestChunking:
    """Test chunking strategies"""
    
    @pytest.fixture
    def sample_text(self):
        return """
        PM-KISAN is a government scheme.
        It provides financial support to farmers.
        Farmers get 6000 rupees annually.
        The scheme is implemented nationwide.
        All farmers are eligible for this scheme.
        """
    
    def test_fixed_window_chunker(self, sample_text):
        """Test fixed window chunking"""
        chunker = FixedWindowChunker(chunk_size=10, overlap=2)
        chunks = chunker.chunk(sample_text, {"scheme_name": "PM-KISAN"})
        
        assert len(chunks) > 0
        assert all(isinstance(c, Chunk) for c in chunks)
        assert all(c.scheme_name == "PM-KISAN" for c in chunks)
    
    def test_semantic_chunker(self, sample_text):
        """Test semantic chunking"""
        chunker = SemanticChunker(max_chunk_size=30)
        chunks = chunker.chunk(sample_text, {"scheme_name": "PM-KISAN"})
        
        assert len(chunks) > 0
        assert all(len(c.content.split()) <= 30 for c in chunks)


class TestEmbeddings:
    """Test embedding generation"""
    
    @pytest.fixture
    def sample_texts(self):
        return [
            "PM-KISAN provides financial support to farmers",
            "Pradhan Mantri Kisan Samman Nidhi scheme",
            "Government agricultural assistance program"
        ]
    
    @pytest.mark.slow
    def test_embedding_generation(self, sample_texts):
        """Test embedding generation"""
        embedder = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
        embeddings = embedder.embed(sample_texts)
        
        assert embeddings.shape[0] == len(sample_texts)
        assert embeddings.shape[1] == 384  # Expected dimension
    
    @pytest.mark.slow
    def test_query_embedding(self):
        """Test query-specific embedding"""
        embedder = SentenceTransformerEmbedder()
        query_embedding = embedder.embed_query("What is PM-KISAN?")
        
        assert query_embedding.shape[0] == 384


class TestVectorDB:
    """Test vector database"""
    
    @pytest.fixture
    def temp_db_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir
    
    def test_faiss_db_creation(self, temp_db_path):
        """Test FAISS DB creation"""
        db = FAISSVectorDB(embedding_dim=384, persist_path=temp_db_path)
        
        # Add vectors
        ids = ["doc1", "doc2", "doc3"]
        embeddings = np.random.rand(3, 384).astype(np.float32)
        metadata = [{"content": f"doc {i}"} for i in range(3)]
        
        db.add(ids, embeddings, metadata)
        
        assert db._index.ntotal == 3
    
    def test_faiss_search(self, temp_db_path):
        """Test FAISS search"""
        db = FAISSVectorDB(embedding_dim=384, persist_path=temp_db_path)
        
        # Add vectors
        ids = ["doc1", "doc2"]
        embeddings = np.random.rand(2, 384).astype(np.float32)
        metadata = [{"content": "doc1"}, {"content": "doc2"}]
        
        db.add(ids, embeddings, metadata)
        
        # Search
        query_embedding = embeddings[0:1]  # Use first as query
        results = db.search(query_embedding, top_k=2)
        
        assert len(results) > 0


class TestBM25:
    """Test BM25 retriever"""
    
    def test_bm25_retrieval(self):
        """Test BM25 retrieval"""
        retriever = BM25Retriever()
        
        corpus = {
            "doc1": "PM-KISAN provides financial support to farmers",
            "doc2": "MUDRA scheme for small businesses",
            "doc3": "Education scheme for students"
        }
        
        retriever.build_index(corpus)
        
        query = "farmer financial support"
        results = retriever.retrieve(query, top_k=2)
        
        assert len(results) > 0
        assert results[0][0] == "doc1"  # Should rank doc1 highest


class TestConfiguration:
    """Test configuration management"""
    
    def test_config_loading(self):
        """Test configuration loading"""
        config = ConfigManager()
        
        # Test basic access
        embeddings_model = config.get("embeddings.primary_model")
        assert embeddings_model is not None
    
    def test_config_dataclass(self):
        """Test configuration dataclass conversion"""
        config = ConfigManager()
        
        embeddings_cfg = config.get_embeddings_config()
        assert embeddings_cfg.primary_model is not None
        assert embeddings_cfg.batch_size > 0


# Integration tests

class TestIntegration:
    """Integration tests"""
    
    @pytest.mark.integration
    @pytest.mark.slow
    def test_end_to_end_retrieval(self):
        """Test end-to-end retrieval (integration test)"""
        from src.embeddings import EmbeddingManager
        from src.vector_db import VectorDBManager
        
        # Create manager
        emb_mgr = EmbeddingManager()
        emb_mgr.create_embedder("all-MiniLM-L6-v2")
        emb_mgr.set_current_embedder("all-MiniLM-L6-v2")
        
        # Create vector DB
        vdb = VectorDBManager(backend="faiss", embedding_dim=384)
        
        # Add documents
        docs = [
            "PM-KISAN provides financial support",
            "MUDRA scheme for business",
            "Education scholarship scheme"
        ]
        
        embeddings = emb_mgr.embed(docs)
        vdb.add(
            ids=[f"doc{i}" for i in range(len(docs))],
            embeddings=embeddings,
            metadata=[{"content": d} for d in docs]
        )
        
        # Query
        query_embedding = emb_mgr.embed_query("farmer support")
        results = vdb.search(query_embedding, top_k=2)
        
        assert len(results) > 0


# Fixtures for common test data

@pytest.fixture
def gov_scheme_samples():
    """Sample government scheme texts"""
    return {
        "PM-KISAN": "Pradhan Mantri Kisan Samman Nidhi provides 6000 rupees annually to farmers.",
        "MUDRA": "Micro Units Development and Refinance Agency Scheme for entrepreneurs.",
        "PM-YASASVI": "Pradhan Mantri Yojana for Students Aspiring for Upliftment through Scholarship for Higher Education."
    }


@pytest.fixture
def sample_embedding():
    """Sample embedding vector"""
    return np.random.rand(384).astype(np.float32)
