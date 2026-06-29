"""
Retrieval Module for Government Scheme Assistant 2.0
Hybrid search, re-ranking, and metadata filtering
"""

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from rank_bm25 import BM25Okapi

from ..core.logger import get_logger
from ..core.exceptions import RetrievalError
from ..vector_db import SearchResult


@dataclass
class RankedResult:
    """Result with ranking metadata"""
    chunk_id: str
    content: str
    score: float
    metadata: Dict
    rank_score: Optional[float] = None
    rerank_score: Optional[float] = None
    confidence: Optional[float] = None


class BM25Retriever:
    """
    BM25 Sparse Retriever
    
    Purpose:
        - Lexical/keyword-based retrieval
        - Complement dense retrieval
        - Good for exact term matching
    
    Algorithm:
        - Build BM25 index from document corpus
        - Rank documents by term frequency and inverse document frequency
    """
    
    def __init__(self):
        self.logger = get_logger(__name__)
        self._bm25_model = None
        self._corpus = {}
        self._id_to_corpus_idx = {}
    
    def build_index(self, corpus: Dict[str, str]) -> None:
        """
        Build BM25 index
        
        Args:
            corpus: Dict mapping chunk_id to document content
        """
        try:
            self._corpus = corpus
            tokenized_corpus = [doc.split() for doc in corpus.values()]
            self._bm25_model = BM25Okapi(tokenized_corpus)
            
            # Create mapping
            for i, chunk_id in enumerate(corpus.keys()):
                self._id_to_corpus_idx[chunk_id] = i
            
            self.logger.info(f"BM25 index built for {len(corpus)} documents")
            
        except Exception as e:
            raise RetrievalError(f"Failed to build BM25 index: {e}")
    
    def retrieve(self, query: str, top_k: int = 50) -> List[Tuple[str, float]]:
        """
        Retrieve documents using BM25
        
        Args:
            query: Query string
            top_k: Number of results
        
        Returns:
            List of (chunk_id, score) tuples
        """
        if self._bm25_model is None:
            return []
        
        try:
            tokens = query.split()
            scores = self._bm25_model.get_scores(tokens)
            
            # Get top-k
            scored_chunks = []
            for chunk_id, corpus_idx in self._id_to_corpus_idx.items():
                scored_chunks.append((chunk_id, scores[corpus_idx]))
            
            scored_chunks.sort(key=lambda x: x[1], reverse=True)
            return scored_chunks[:top_k]
            
        except Exception as e:
            raise RetrievalError(f"BM25 retrieval failed: {e}")


class ReRanker:
    """
    Cross-encoder Re-ranking
    
    Purpose:
        - Re-rank retrieved documents using a cross-encoder
        - Improve relevance of final results
        - Better ranking than embedding similarity alone
    
    Design:
        - Uses cross-encoder models from SentenceTransformers
        - Pairwise ranking for accurate scoring
    """
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"):
        from sentence_transformers import CrossEncoder
        
        self.model_name = model_name
        self.logger = get_logger(__name__)
        
        try:
            self.model = CrossEncoder(model_name)
        except Exception as e:
            self.logger.error(f"Failed to load re-ranker model: {e}")
            self.model = None
    
    def rerank(self,
               query: str,
               candidates: List[Dict]) -> List[Dict]:
        """
        Re-rank candidates
        
        Args:
            query: Query string
            candidates: List of candidate documents
        
        Returns:
            Re-ranked documents
        """
        if self.model is None or len(candidates) == 0:
            return candidates
        
        try:
            # Prepare pairs
            pairs = [(query, doc.get("content", "")) for doc in candidates]
            
            # Score
            scores = self.model.predict(pairs)
            
            # Add scores to candidates
            for i, doc in enumerate(candidates):
                doc["rerank_score"] = float(scores[i])
            
            # Sort by rerank score
            candidates.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
            
            return candidates
            
        except Exception as e:
            self.logger.error(f"Re-ranking failed: {e}")
            return candidates


class HybridRetriever:
    """
    Hybrid Retriever combining BM25 and Dense Retrieval
    
    Purpose:
        - Combine sparse (BM25) and dense (embeddings) retrieval
        - Balance lexical and semantic matching
        - Improved recall and precision
    
    Algorithm:
        1. Get top-k results from dense retrieval
        2. Get top-k results from BM25
        3. Merge and normalize scores
        4. Re-rank with cross-encoder
    """
    
    def __init__(self,
                 dense_weight: float = 0.7,
                 sparse_weight: float = 0.3,
                 enable_reranking: bool = True):
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.enable_reranking = enable_reranking
        self.logger = get_logger(__name__)
        
        self.bm25 = BM25Retriever()
        self.reranker = ReRanker() if enable_reranking else None
    
    def retrieve(self,
                 query: str,
                 query_embedding: np.ndarray,
                 dense_results: List[SearchResult],
                 top_k: int = 5) -> List[RankedResult]:
        """
        Perform hybrid retrieval
        
        Args:
            query: Query string
            query_embedding: Query embedding for dense retrieval
            dense_results: Results from dense retrieval
            top_k: Final number of results
        
        Returns:
            List of RankedResult
        """
        try:
            # Merge dense results
            merged: Dict[str, Dict] = {}
            
            for i, result in enumerate(dense_results):
                score = result.score
                merged[result.chunk_id] = {
                    "chunk_id": result.chunk_id,
                    "content": result.content,
                    "metadata": result.metadata,
                    "dense_score": score,
                    "rank": i + 1
                }
            
            # Get BM25 results if index is built
            if self.bm25._bm25_model:
                bm25_results = self.bm25.retrieve(query, top_k=len(merged))
                
                # Normalize and add BM25 scores
                if bm25_results:
                    max_score = max(score for _, score in bm25_results)
                    for chunk_id, score in bm25_results:
                        norm_score = score / (max_score + 1e-8)
                        
                        if chunk_id in merged:
                            merged[chunk_id]["sparse_score"] = norm_score
                        else:
                            merged[chunk_id] = {
                                "chunk_id": chunk_id,
                                "content": "",
                                "metadata": {},
                                "sparse_score": norm_score
                            }
            
            # Compute hybrid scores
            for chunk_data in merged.values():
                dense_score = chunk_data.get("dense_score", 0)
                sparse_score = chunk_data.get("sparse_score", 0)
                
                hybrid_score = (
                    self.dense_weight * dense_score +
                    self.sparse_weight * sparse_score
                )
                chunk_data["hybrid_score"] = hybrid_score
            
            # Sort by hybrid score
            ranked = sorted(
                merged.values(),
                key=lambda x: x.get("hybrid_score", 0),
                reverse=True
            )
            
            # Re-rank if enabled
            if self.enable_reranking and self.reranker and self.reranker.model:
                ranked = self.reranker.rerank(query, ranked)
            
            # Create RankedResult objects
            results = []
            for i, item in enumerate(ranked[:top_k]):
                results.append(RankedResult(
                    chunk_id=item["chunk_id"],
                    content=item.get("content", ""),
                    score=item.get("hybrid_score", item.get("rerank_score", 0)),
                    metadata=item.get("metadata", {}),
                    rank_score=item.get("hybrid_score"),
                    rerank_score=item.get("rerank_score"),
                    confidence=item.get("hybrid_score")
                ))
            
            return results
            
        except Exception as e:
            raise RetrievalError(f"Hybrid retrieval failed: {e}")
    
    def build_bm25_index(self, corpus: Dict[str, str]) -> None:
        """Build BM25 index"""
        self.bm25.build_index(corpus)


class MetadataFilter:
    """
    Metadata-based filtering
    
    Purpose:
        - Filter results by scheme category
        - Filter by document metadata
        - Support multiple filter types
    """
    
    @staticmethod
    def filter_by_category(results: List[RankedResult],
                          categories: List[str]) -> List[RankedResult]:
        """Filter results by category"""
        return [
            r for r in results
            if r.metadata.get("category") in categories
        ]
    
    @staticmethod
    def filter_by_scheme(results: List[RankedResult],
                        schemes: List[str]) -> List[RankedResult]:
        """Filter results by scheme name"""
        return [
            r for r in results
            if r.metadata.get("scheme_name") in schemes
        ]
    
    @staticmethod
    def filter_by_score_threshold(results: List[RankedResult],
                                 threshold: float) -> List[RankedResult]:
        """Filter results by score threshold"""
        return [r for r in results if r.score >= threshold]
