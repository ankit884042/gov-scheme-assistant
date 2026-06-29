"""
Source module initialization
Exposes main components for easy importing
"""

from src.core import ConfigManager, Logger
from src.pdf_processing import PDFProcessor
from src.embeddings import EmbeddingManager
from src.vector_db import VectorDBManager
from src.retrieval import HybridRetriever
from src.llm import LLMManager
from src.rag import RAGPipeline

__version__ = "2.0.0"

__all__ = [
    "ConfigManager",
    "Logger",
    "PDFProcessor",
    "EmbeddingManager",
    "VectorDBManager",
    "HybridRetriever",
    "LLMManager",
    "RAGPipeline"
]
