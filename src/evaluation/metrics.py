"""
Evaluation metrics for RAG system
Precision, Recall, MRR, NDCG, etc.
"""

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import numpy as np

from ..core.logger import get_logger


@dataclass
class EvaluationMetrics:
    """RAG evaluation metrics"""
    precision_at_1: float
    precision_at_5: float
    recall_at_5: float
    mrr: float  # Mean Reciprocal Rank
    ndcg_at_5: float
    hallucination_rate: float
    answer_relevance: float
    latency_ms: float


class MetricsCalculator:
    """
    Calculate retrieval and generation metrics
    
    Purpose:
        - Evaluate retrieval quality
        - Measure generation accuracy
        - Track system performance
    """
    
    def __init__(self):
        self.logger = get_logger(__name__)
    
    @staticmethod
    def precision_at_k(retrieved: List[str],
                      relevant: List[str],
                      k: int = 5) -> float:
        """
        Calculate Precision@K
        
        Precision@k = (# relevant results in top-k) / k
        """
        top_k = retrieved[:k]
        relevant_in_top_k = sum(1 for r in top_k if r in relevant)
        return relevant_in_top_k / k if k > 0 else 0
    
    @staticmethod
    def recall_at_k(retrieved: List[str],
                   relevant: List[str],
                   k: int = 5) -> float:
        """
        Calculate Recall@K
        
        Recall@k = (# relevant results in top-k) / (total # relevant)
        """
        top_k = retrieved[:k]
        relevant_in_top_k = sum(1 for r in top_k if r in relevant)
        return relevant_in_top_k / len(relevant) if len(relevant) > 0 else 0
    
    @staticmethod
    def mean_reciprocal_rank(retrieved: List[str],
                            relevant: List[str]) -> float:
        """
        Calculate Mean Reciprocal Rank
        
        MRR = 1/rank of first relevant result
        """
        for i, item in enumerate(retrieved, 1):
            if item in relevant:
                return 1.0 / i
        return 0.0
    
    @staticmethod
    def ndcg_at_k(retrieved: List[str],
                 scores: List[float],
                 relevant: List[str],
                 k: int = 5) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain
        
        NDCG@k evaluates ranking quality considering relevance scores
        """
        # DCG: sum of relevance scores weighted by position
        dcg = 0
        for i, item in enumerate(retrieved[:k], 1):
            relevance = 1 if item in relevant else 0
            dcg += relevance / np.log2(i + 1)
        
        # Ideal DCG (all relevant items ranked first)
        idcg = 0
        for i in range(min(len(relevant), k)):
            idcg += 1 / np.log2(i + 2)
        
        return dcg / idcg if idcg > 0 else 0
    
    @staticmethod
    def hallucination_rate(generated_text: str,
                          source_text: str,
                          threshold: float = 0.3) -> float:
        """
        Estimate hallucination rate
        
        Simple heuristic: low overlap between generated and source
        """
        gen_words = set(generated_text.lower().split())
        src_words = set(source_text.lower().split())
        
        overlap = len(gen_words & src_words) / max(len(gen_words), 1)
        
        # If overlap is low, likely hallucinating
        return 1 - overlap if overlap < threshold else 0


class RAGEvaluator:
    """
    Comprehensive RAG system evaluator
    
    Purpose:
        - Evaluate entire RAG pipeline
        - Generate evaluation reports
        - Track metrics over time
    """
    
    def __init__(self):
        self.logger = get_logger(__name__)
        self.metrics_calc = MetricsCalculator()
        self.results = []
    
    def evaluate_retrieval(self,
                          retrieved_ids: List[str],
                          relevant_ids: List[str],
                          scores: Optional[List[float]] = None) -> Dict:
        """
        Evaluate retrieval quality
        
        Args:
            retrieved_ids: IDs of retrieved documents
            relevant_ids: IDs of relevant documents (ground truth)
            scores: Relevance scores (optional)
        
        Returns:
            Dictionary of metrics
        """
        if scores is None:
            scores = [1.0] * len(retrieved_ids)
        
        metrics = {
            "precision_at_1": self.metrics_calc.precision_at_k(retrieved_ids, relevant_ids, k=1),
            "precision_at_5": self.metrics_calc.precision_at_k(retrieved_ids, relevant_ids, k=5),
            "recall_at_5": self.metrics_calc.recall_at_k(retrieved_ids, relevant_ids, k=5),
            "mrr": self.metrics_calc.mean_reciprocal_rank(retrieved_ids, relevant_ids),
            "ndcg_at_5": self.metrics_calc.ndcg_at_k(retrieved_ids, scores, relevant_ids, k=5)
        }
        
        return metrics
    
    def evaluate_generation(self,
                           generated_text: str,
                           reference_text: str,
                           source_text: str) -> Dict:
        """
        Evaluate generated answer
        
        Args:
            generated_text: Generated answer
            reference_text: Reference answer
            source_text: Source context
        
        Returns:
            Generation metrics
        """
        metrics = {
            "hallucination_rate": self.metrics_calc.hallucination_rate(
                generated_text, source_text
            ),
            "length_ratio": len(generated_text) / max(len(reference_text), 1),
        }
        
        return metrics
    
    def evaluate_pipeline(self,
                         test_cases: List[Dict],
                         rag_pipeline) -> EvaluationMetrics:
        """
        Full pipeline evaluation
        
        Args:
            test_cases: List of test cases with:
                - query: User query
                - relevant_ids: Ground truth relevant docs
            rag_pipeline: RAG pipeline instance
        
        Returns:
            Overall evaluation metrics
        """
        all_metrics = []
        
        for test_case in test_cases:
            query = test_case["query"]
            relevant_ids = test_case.get("relevant_ids", [])
            
            # Get RAG response
            response = rag_pipeline.answer_question(query, top_k=5)
            
            # Extract retrieved IDs
            retrieved_ids = [c.chunk_id for c in response.retrieved_chunks]
            
            # Evaluate retrieval
            retrieval_metrics = self.evaluate_retrieval(
                retrieved_ids, relevant_ids
            )
            
            all_metrics.append(retrieval_metrics)
        
        # Aggregate metrics
        if all_metrics:
            avg_metrics = {
                key: np.mean([m[key] for m in all_metrics])
                for key in all_metrics[0].keys()
            }
            
            return EvaluationMetrics(
                precision_at_1=avg_metrics.get("precision_at_1", 0),
                precision_at_5=avg_metrics.get("precision_at_5", 0),
                recall_at_5=avg_metrics.get("recall_at_5", 0),
                mrr=avg_metrics.get("mrr", 0),
                ndcg_at_5=avg_metrics.get("ndcg_at_5", 0),
                hallucination_rate=0,  # Computed separately
                answer_relevance=0,  # Computed separately
                latency_ms=0
            )
        
        return EvaluationMetrics(
            precision_at_1=0, precision_at_5=0, recall_at_5=0,
            mrr=0, ndcg_at_5=0, hallucination_rate=0,
            answer_relevance=0, latency_ms=0
        )
    
    def generate_report(self, metrics: EvaluationMetrics) -> str:
        """Generate evaluation report"""
        report = f"""
        ╔════════════════════════════════════════════════════╗
        │         RAG System Evaluation Report               │
        ╚════════════════════════════════════════════════════╝
        
        Retrieval Metrics:
        ──────────────────
        Precision@1:     {metrics.precision_at_1:.3f}
        Precision@5:     {metrics.precision_at_5:.3f}
        Recall@5:        {metrics.recall_at_5:.3f}
        MRR:             {metrics.mrr:.3f}
        NDCG@5:          {metrics.ndcg_at_5:.3f}
        
        Generation Metrics:
        ───────────────────
        Hallucination Rate:  {metrics.hallucination_rate:.3f}
        Answer Relevance:    {metrics.answer_relevance:.3f}
        
        Performance:
        ────────────
        Average Latency:     {metrics.latency_ms:.2f}ms
        """
        
        return report
