"""
RAG (Retrieval-Augmented Generation) Pipeline for Government Scheme Assistant 2.0
Orchestrates PDF processing, embedding, retrieval, and generation
"""

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
import json
import os

from ..core.logger import get_logger
from ..core.exceptions import RAGPipelineError
from ..pdf_processing import PDFProcessor, ProcessedDocument
from ..pdf_processing.chunking import ChunkingPipeline, ChunkingStrategy, Chunk
from ..embeddings import EmbeddingManager
from ..vector_db import VectorDBManager, SearchResult
from ..retrieval import HybridRetriever, MetadataFilter, RankedResult
from ..llm import LLMManager, PromptTemplate, GeneratedAnswer


@dataclass
class RAGResponse:
    """Complete RAG response with all metadata"""
    answer: str
    query: str
    retrieved_chunks: List[RankedResult]
    generated_by_model: str
    confidence_score: Optional[float] = None
    is_hallucinatory: Optional[bool] = None
    latency_ms: Optional[float] = None
    metadata: Optional[Dict] = None


class RAGPipeline:
    """
    Complete RAG Pipeline
    
    Purpose:
        - Orchestrate entire RAG workflow
        - Coordinate PDF ingestion, chunking, embedding, retrieval, generation
        - Handle error recovery and logging
    
    Pipeline Steps:
        1. Document Ingestion (PDF processing)
        2. Text Chunking
        3. Embedding Generation
        4. Vector Database Indexing
        5. Query Processing
        6. Hybrid Retrieval
        7. Re-ranking
        8. Context Compression
        9. LLM Generation
        10. Hallucination Detection
    """
    
    def __init__(self,
                 embedding_model: str = "BAAI/bge-small-en-v1.5",
                 llm_model: str = "mistral:7b-instruct",
                 vector_db_backend: str = "faiss",
                 chunking_strategy: ChunkingStrategy = ChunkingStrategy.SEMANTIC):
        self.logger = get_logger(__name__)
        
        # Initialize components
        self.embedding_manager = EmbeddingManager()
        self.embedding_manager.create_embedder(embedding_model)
        self.embedding_manager.set_current_embedder(embedding_model)
        
        self.vector_db = VectorDBManager(
            backend=vector_db_backend,
            embedding_dim=self.embedding_manager._current_embedder.get_dimension()
        )
        
        self.llm_manager = LLMManager(default_model=llm_model)
        self.llm_manager.load_model(llm_model)
        self.llm_manager.set_current_model(llm_model)
        
        self.pdf_processor = PDFProcessor()
        self.chunking_pipeline = ChunkingPipeline(strategy=chunking_strategy)
        # Cross-encoder reranking improves ranking but loads an extra model
        # (~300 MB). Disable it (ENABLE_RERANKING=false) on memory-limited hosts
        # such as Streamlit Community Cloud.
        enable_reranking = os.getenv("ENABLE_RERANKING", "true").strip().lower() != "false"
        self.retriever = HybridRetriever(enable_reranking=enable_reranking)
        
        self._corpus = {}  # For BM25 indexing
        self._chunk_metadata = {}  # Track chunk metadata
        
        self.logger.info("RAG Pipeline initialized successfully")
    
    # ============================================================================
    # DOCUMENT INGESTION PHASE
    # ============================================================================
    
    def ingest_pdf_directory(self, directory: str) -> Dict[str, ProcessedDocument]:
        """
        Ingest all PDFs from a directory
        
        Purpose:
            - Process entire dataset of PDFs
            - Extract and organize documents
            - Preserve metadata
        
        Args:
            directory: Path to PDF directory
        
        Returns:
            Dict mapping filenames to ProcessedDocuments
        """
        try:
            self.logger.info(f"Ingesting PDFs from {directory}")
            documents = self.pdf_processor.process_directory(directory)
            
            result = {}
            for doc in documents:
                if doc.processing_status == "success":
                    result[doc.filename] = doc
            
            self.logger.info(f"Ingested {len(result)} documents successfully")
            return result
            
        except Exception as e:
            raise RAGPipelineError(f"PDF ingestion failed: {e}")
    
    # ============================================================================
    # CHUNKING AND EMBEDDING PHASE
    # ============================================================================
    
    def process_documents(self, documents: List[ProcessedDocument]) -> List[Chunk]:
        """
        Chunk and embed documents
        
        Purpose:
            - Convert documents to chunks
            - Generate embeddings
            - Build vector index
        
        Args:
            documents: Processed documents
        
        Returns:
            List of chunks
        """
        try:
            all_chunks = []
            
            for doc in documents:
                self.logger.info(f"Processing chunks for {doc.filename}")
                
                chunks = self.chunking_pipeline.chunk_document(
                    text=doc.full_text,
                    scheme_name=doc.scheme_name,
                    category=doc.category
                )
                
                all_chunks.extend(chunks)
            
            # Generate embeddings
            self.logger.info(f"Generating embeddings for {len(all_chunks)} chunks")
            texts = [chunk.content for chunk in all_chunks]
            embeddings = self.embedding_manager.embed(texts)
            
            # Add to vector database
            ids = [chunk.chunk_id for chunk in all_chunks]
            metadata_list = [
                {
                    "content": chunk.content,
                    "scheme_name": chunk.scheme_name,
                    "category": chunk.category,
                    "page_number": chunk.page_number,
                    **chunk.metadata
                }
                for chunk in all_chunks
            ]
            
            self.vector_db.add(ids, embeddings, metadata_list, auto_save=True)
            
            # Build BM25 index
            self._corpus = {chunk.chunk_id: chunk.content for chunk in all_chunks}
            self.retriever.build_bm25_index(self._corpus)
            
            # Store metadata
            for chunk in all_chunks:
                self._chunk_metadata[chunk.chunk_id] = {
                    "scheme_name": chunk.scheme_name,
                    "category": chunk.category,
                    "page_number": chunk.page_number
                }
            
            self.logger.info(
                f"Successfully processed {len(all_chunks)} chunks "
                f"with embeddings and BM25 index"
            )
            
            return all_chunks
            
        except Exception as e:
            raise RAGPipelineError(f"Document processing failed: {e}")
    
    # ============================================================================
    # RETRIEVAL PHASE
    # ============================================================================
    
    def retrieve(self,
                 query: str,
                 top_k: int = 5,
                 category_filter: Optional[List[str]] = None,
                 score_threshold: float = 0.3) -> List[RankedResult]:
        """
        Retrieve relevant documents
        
        Purpose:
            - Perform hybrid search (BM25 + dense)
            - Apply metadata filters
            - Re-rank results
        
        Args:
            query: User query
            top_k: Number of results
            category_filter: Filter by categories
            score_threshold: Minimum score threshold
        
        Returns:
            List of ranked results
        """
        try:
            # Embed query
            query_embedding = self.embedding_manager.embed_query(query)
            
            # Dense retrieval
            dense_results = self.vector_db.search(query_embedding, top_k=top_k*2)
            
            # Hybrid retrieval with re-ranking
            results = self.retriever.retrieve(
                query=query,
                query_embedding=query_embedding,
                dense_results=dense_results,
                top_k=top_k
            )
            
            # Apply filters
            if category_filter:
                results = MetadataFilter.filter_by_category(results, category_filter)
            
            results = MetadataFilter.filter_by_score_threshold(results, score_threshold)
            
            self.logger.info(f"Retrieved {len(results)} documents for query: {query}")
            
            return results
            
        except Exception as e:
            raise RAGPipelineError(f"Retrieval failed: {e}")
    
    # ============================================================================
    # CONTEXT COMPRESSION PHASE
    # ============================================================================
    
    def compress_context(self,
                        chunks: List[RankedResult],
                        max_tokens: int = 3000) -> str:
        """
        Compress context to fit in LLM context window
        
        Purpose:
            - Select most relevant chunks
            - Limit context size
            - Preserve key information
        
        Args:
            chunks: Retrieved chunks
            max_tokens: Maximum tokens
        
        Returns:
            Compressed context
        """
        context_parts = []
        token_count = 0
        
        for chunk in chunks:
            chunk_tokens = len(chunk.content.split()) * 1.3  # Rough estimation
            
            if token_count + chunk_tokens <= max_tokens:
                context_parts.append(
                    f"[{chunk.metadata.get('scheme_name', 'Unknown')}]\n{chunk.content}"
                )
                token_count += chunk_tokens
            else:
                break
        
        return "\n\n".join(context_parts)
    
    # ============================================================================
    # ANSWER GENERATION PHASE
    # ============================================================================
    
    def generate_answer(self,
                       query: str,
                       context: str,
                       temperature: float = 0.2,
                       max_tokens: int = 1024) -> GeneratedAnswer:
        """
        Generate answer using LLM
        
        Purpose:
            - Generate grounded answer from context
            - Use consistent prompt template
            - Track generation metadata
        
        Args:
            query: User query
            context: Retrieved context
            temperature: Generation temperature
            max_tokens: Maximum tokens to generate (lower = faster)
        
        Returns:
            GeneratedAnswer
        """
        try:
            prompt = PromptTemplate.rag_prompt(query, context)
            answer = self.llm_manager.generate(
                prompt,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            return answer
            
        except Exception as e:
            raise RAGPipelineError(f"Answer generation failed: {e}")
    
    # ============================================================================
    # HALLUCINATION DETECTION PHASE
    # ============================================================================
    
    def check_hallucination(self,
                           answer: str,
                           context: str) -> Tuple[bool, float]:
        """
        Detect if answer is hallucinating
        
        Purpose:
            - Verify answer is grounded in context
            - Identify unsupported claims
            - Return confidence score
        
        Args:
            answer: Generated answer
            context: Source context
        
        Returns:
            Tuple of (is_hallucinating, confidence)
        """
        try:
            # Simple heuristic: check if key terms from answer appear in context
            answer_words = set(answer.lower().split())
            context_words = set(context.lower().split())
            
            # Calculate overlap
            overlap = len(answer_words & context_words) / max(len(answer_words), 1)
            
            # If overlap is too low, likely hallucinating
            is_hallucinating = overlap < 0.3
            confidence = overlap
            
            return is_hallucinating, confidence
            
        except Exception as e:
            self.logger.warning(f"Hallucination check failed: {e}")
            return False, 0.5  # Default: not hallucinating
    
    # ============================================================================
    # MAIN PIPELINE ORCHESTRATION
    # ============================================================================
    
    def answer_question(self,
                       query: str,
                       top_k: int = 5,
                       category_filter: Optional[List[str]] = None,
                       enable_hallucination_check: bool = True,
                       max_tokens: int = 1024) -> RAGResponse:
        """
        End-to-end pipeline: Query → Answer
        
        Purpose:
            - Orchestrate entire RAG workflow
            - Handle errors gracefully
            - Return comprehensive response
        
        Args:
            query: User query
            top_k: Number of retrieved documents
            category_filter: Optional category filter
            enable_hallucination_check: Check for hallucinations
        
        Returns:
            RAGResponse with complete metadata
        """
        import time
        
        try:
            start_time = time.time()
            
            # Retrieve
            retrieved_chunks = self.retrieve(
                query,
                top_k=top_k,
                category_filter=category_filter
            )
            
            if not retrieved_chunks:
                return RAGResponse(
                    answer="I couldn't find relevant information in the knowledge base.",
                    query=query,
                    retrieved_chunks=[],
                    generated_by_model=self.llm_manager.get_current_model_name(),
                    confidence_score=0.0,
                    latency_ms=(time.time() - start_time) * 1000
                )
            
            # Compress context
            context = self.compress_context(retrieved_chunks)
            
            # Generate answer
            generated_answer = self.generate_answer(query, context, max_tokens=max_tokens)
            
            # Check hallucination
            is_hallucinating = None
            confidence = None
            
            if enable_hallucination_check:
                is_hallucinating, confidence = self.check_hallucination(
                    generated_answer.answer,
                    context
                )
            
            # Create response
            response = RAGResponse(
                answer=generated_answer.answer,
                query=query,
                retrieved_chunks=retrieved_chunks,
                generated_by_model=self.llm_manager.get_current_model_name(),
                confidence_score=confidence,
                is_hallucinatory=is_hallucinating,
                latency_ms=(time.time() - start_time) * 1000,
                metadata={
                    "tokens_used": generated_answer.tokens_used,
                    "num_retrieved_chunks": len(retrieved_chunks),
                    "embedding_model": self.embedding_manager.get_current_model_name(),
                    "vector_db_backend": self.vector_db.backend
                }
            )
            
            self.logger.info(f"Generated answer for query: {query}")
            
            return response
            
        except Exception as e:
            self.logger.error(f"Pipeline error: {e}")
            raise RAGPipelineError(f"Pipeline error: {e}")
    
    # ============================================================================
    # UTILITY METHODS
    # ============================================================================
    
    def get_pipeline_stats(self) -> Dict:
        """Get pipeline statistics"""
        return {
            "embedding_model": self.embedding_manager.get_current_model_name(),
            "llm_model": self.llm_manager.get_current_model_name(),
            "vector_db": self.vector_db.get_stats(),
            "total_chunks": len(self._chunk_metadata),
            "categories": list(set(
                m.get("category") for m in self._chunk_metadata.values()
            ))
        }
    
    def save_pipeline_state(self, save_path: str) -> None:
        """Save pipeline state"""
        self.vector_db.save()
        self.logger.info(f"Pipeline state saved")
    
    def load_pipeline_state(self, load_path: str) -> None:
        """Load pipeline state"""
        self.vector_db.load()
        
        metadata = getattr(self.vector_db._db, "_metadata", {})
        self._corpus = {
            chunk_id: chunk_metadata.get("content", "")
            for chunk_id, chunk_metadata in metadata.items()
            if chunk_metadata.get("content")
        }
        self._chunk_metadata = {
            chunk_id: {
                "scheme_name": chunk_metadata.get("scheme_name", ""),
                "category": chunk_metadata.get("category", ""),
                "page_number": chunk_metadata.get("page_number", 0)
            }
            for chunk_id, chunk_metadata in metadata.items()
        }
        
        if self._corpus:
            self.retriever.build_bm25_index(self._corpus)
        
        self.logger.info(f"Pipeline state loaded")
