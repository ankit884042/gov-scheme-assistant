"""
Semantic Chunking for Government Scheme Assistant 2.0
Advanced chunking strategies for optimal retrieval
"""

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod
import re
from enum import Enum

from ..core.logger import get_logger


class ChunkingStrategy(Enum):
    """Available chunking strategies"""
    FIXED = "fixed"
    SLIDING = "sliding"
    SEMANTIC = "semantic"
    DOCUMENT_AWARE = "document_aware"


@dataclass
class Chunk:
    """Represents a text chunk"""
    content: str
    chunk_id: str
    page_number: int = 0
    scheme_name: str = ""
    category: str = ""
    start_index: int = 0
    end_index: int = 0
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BaseChunker(ABC):
    """Abstract base class for chunking strategies"""
    
    @abstractmethod
    def chunk(self, 
              text: str,
              metadata: Optional[Dict] = None) -> List[Chunk]:
        """Chunk text into segments"""
        pass


class FixedWindowChunker(BaseChunker):
    """
    Fixed window chunking strategy
    
    Purpose:
        - Simple, deterministic chunking
        - Works for documents with consistent structure
        - Good baseline strategy
    """
    
    def __init__(self, chunk_size: int = 512, overlap: int = 128):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.logger = get_logger(__name__)
    
    def chunk(self,
              text: str,
              metadata: Optional[Dict] = None) -> List[Chunk]:
        """
        Chunk text using fixed window
        
        Args:
            text: Input text
            metadata: Document metadata
        
        Returns:
            List of chunks
        """
        if metadata is None:
            metadata = {}
        
        chunks = []
        words = text.split()
        
        start_idx = 0
        chunk_id = 0
        
        while start_idx < len(words):
            end_idx = min(start_idx + self.chunk_size, len(words))
            chunk_words = words[start_idx:end_idx]
            chunk_text = " ".join(chunk_words)
            
            chunks.append(Chunk(
                content=chunk_text,
                chunk_id=f"{metadata.get('scheme_name', 'doc')}_{chunk_id}",
                scheme_name=metadata.get("scheme_name", ""),
                category=metadata.get("category", ""),
                page_number=metadata.get("page_number", 0),
                metadata=metadata.copy()
            ))
            
            # Move start pointer considering overlap
            start_idx += (self.chunk_size - self.overlap)
            chunk_id += 1
        
        self.logger.info(f"Created {len(chunks)} chunks using fixed window")
        return chunks


class SemanticChunker(BaseChunker):
    """
    Semantic chunking strategy
    
    Purpose:
        - Chunk at semantic boundaries (sentences, paragraphs)
        - Preserve context better than fixed windows
        - Reduces fragmentation of concepts
    
    Algorithm:
        1. Split text into sentences
        2. Group sentences until threshold
        3. Merge small chunks to avoid fragmentation
    """
    
    def __init__(self,
                 max_chunk_size: int = 512,
                 min_chunk_size: int = 50,
                 sentence_splitter_pattern: Optional[str] = None):
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.sentence_splitter_pattern = (
            sentence_splitter_pattern or
            r'(?<=[.!?])\s+(?=[A-Z])|(?<=[.!?])\n+'
        )
        self.logger = get_logger(__name__)
    
    def chunk(self,
              text: str,
              metadata: Optional[Dict] = None) -> List[Chunk]:
        """
        Chunk text using semantic boundaries
        
        Args:
            text: Input text
            metadata: Document metadata
        
        Returns:
            List of chunks
        """
        if metadata is None:
            metadata = {}
        
        # Split into sentences
        sentences = re.split(self.sentence_splitter_pattern, text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        # Group sentences into chunks
        chunks_list = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence.split())
            
            if current_length + sentence_length <= self.max_chunk_size:
                current_chunk.append(sentence)
                current_length += sentence_length
            else:
                if current_chunk:
                    chunk_text = " ".join(current_chunk)
                    if len(chunk_text.split()) >= self.min_chunk_size:
                        chunks_list.append(chunk_text)
                
                current_chunk = [sentence]
                current_length = sentence_length
        
        # Add remaining chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            if len(chunk_text.split()) >= self.min_chunk_size or not chunks_list:
                chunks_list.append(chunk_text)
        
        # Convert to Chunk objects
        chunks = []
        for chunk_id, chunk_text in enumerate(chunks_list):
            chunks.append(Chunk(
                content=chunk_text,
                chunk_id=f"{metadata.get('scheme_name', 'doc')}_{chunk_id}",
                scheme_name=metadata.get("scheme_name", ""),
                category=metadata.get("category", ""),
                page_number=metadata.get("page_number", 0),
                metadata=metadata.copy()
            ))
        
        self.logger.info(f"Created {len(chunks)} chunks using semantic chunking")
        return chunks


class DocumentAwareChunker(BaseChunker):
    """
    Document-aware chunking strategy
    
    Purpose:
        - Respects document structure (headings, sections)
        - Preserves hierarchical information
        - Better for structured government documents
    
    Algorithm:
        1. Identify sections by headings/markers
        2. Chunk within each section
        3. Preserve section metadata
    """
    
    def __init__(self,
                 max_chunk_size: int = 512,
                 min_chunk_size: int = 50):
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.logger = get_logger(__name__)
    
    def _identify_sections(self, text: str) -> List[Tuple[str, str]]:
        """
        Identify sections in document
        
        Returns:
            List of (section_header, section_content) tuples
        """
        # Patterns for section headers
        header_pattern = r'^[A-Z][A-Z\s\-:]{5,}$'
        
        sections = []
        current_section = ""
        current_content = []
        
        for line in text.split('\n'):
            line = line.strip()
            
            if re.match(header_pattern, line):
                # Save previous section
                if current_section or current_content:
                    sections.append((
                        current_section,
                        " ".join(current_content)
                    ))
                
                current_section = line
                current_content = []
            else:
                current_content.append(line)
        
        # Add last section
        if current_section or current_content:
            sections.append((current_section, " ".join(current_content)))
        
        return sections
    
    def chunk(self,
              text: str,
              metadata: Optional[Dict] = None) -> List[Chunk]:
        """
        Chunk text respecting document structure
        
        Args:
            text: Input text
            metadata: Document metadata
        
        Returns:
            List of chunks
        """
        if metadata is None:
            metadata = {}
        
        sections = self._identify_sections(text)
        chunks = []
        chunk_id = 0
        
        for section_header, section_content in sections:
            # Chunk section content
            words = section_content.split()
            
            start_idx = 0
            while start_idx < len(words):
                end_idx = min(start_idx + self.max_chunk_size, len(words))
                chunk_words = words[start_idx:end_idx]
                chunk_text = " ".join(chunk_words)
                
                if len(chunk_text.split()) >= self.min_chunk_size:
                    chunks.append(Chunk(
                        content=chunk_text,
                        chunk_id=f"{metadata.get('scheme_name', 'doc')}_{chunk_id}",
                        scheme_name=metadata.get("scheme_name", ""),
                        category=metadata.get("category", ""),
                        page_number=metadata.get("page_number", 0),
                        metadata={
                            **metadata,
                            "section_header": section_header
                        }
                    ))
                    chunk_id += 1
                
                start_idx += self.max_chunk_size
        
        self.logger.info(f"Created {len(chunks)} chunks using document-aware strategy")
        return chunks


class ChunkingPipeline:
    """
    Comprehensive chunking pipeline
    
    Purpose:
        - Orchestrate chunking process
        - Support multiple strategies
        - Handle batch processing
    """
    
    def __init__(self, strategy: ChunkingStrategy = ChunkingStrategy.SEMANTIC):
        self.strategy = strategy
        self._initialize_chunker()
        self.logger = get_logger(__name__)
    
    def _initialize_chunker(self) -> None:
        """Initialize chunker based on strategy"""
        if self.strategy == ChunkingStrategy.FIXED:
            self.chunker = FixedWindowChunker()
        elif self.strategy == ChunkingStrategy.SEMANTIC:
            self.chunker = SemanticChunker()
        elif self.strategy == ChunkingStrategy.DOCUMENT_AWARE:
            self.chunker = DocumentAwareChunker()
        else:
            self.chunker = SemanticChunker()  # Default
    
    def chunk_document(self,
                      text: str,
                      scheme_name: str,
                      category: str,
                      page_number: int = 0) -> List[Chunk]:
        """
        Chunk a single document
        
        Args:
            text: Document text
            scheme_name: Scheme name
            category: Scheme category
            page_number: Page number
        
        Returns:
            List of chunks
        """
        metadata = {
            "scheme_name": scheme_name,
            "category": category,
            "page_number": page_number
        }
        
        chunks = self.chunker.chunk(text, metadata)
        
        self.logger.info(
            f"Chunked {scheme_name} into {len(chunks)} chunks "
            f"using {self.strategy.value} strategy"
        )
        
        return chunks
    
    def batch_chunk_documents(self,
                             documents: List[Dict]) -> List[Chunk]:
        """
        Chunk multiple documents
        
        Args:
            documents: List of dicts with keys:
                      - text: Document text
                      - scheme_name: Scheme name
                      - category: Category
        
        Returns:
            Flattened list of chunks
        """
        all_chunks = []
        
        for doc in documents:
            chunks = self.chunk_document(
                text=doc["text"],
                scheme_name=doc["scheme_name"],
                category=doc["category"],
                page_number=doc.get("page_number", 0)
            )
            all_chunks.extend(chunks)
        
        return all_chunks
