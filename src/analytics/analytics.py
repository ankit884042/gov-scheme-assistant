"""
Analytics module for Government Scheme Assistant 2.0
Query tracking, metrics collection, and reporting
"""

from typing import Dict, List, Optional
from datetime import datetime
from dataclasses import dataclass, asdict
import json
from pathlib import Path

from ..core.logger import get_logger


@dataclass
class QueryRecord:
    """Record of a user query and system response"""
    timestamp: str
    query: str
    num_retrieved: int
    latency_ms: float
    model_used: str
    confidence_score: Optional[float]
    was_helpful: Optional[bool] = None
    category_filters: Optional[List[str]] = None


class QueryAnalytics:
    """
    Analytics engine for query tracking and analysis
    
    Purpose:
        - Track user queries and system responses
        - Calculate usage statistics
        - Identify popular schemes
        - Monitor system performance
    """
    
    def __init__(self, analytics_dir: str = "./data/analytics"):
        self.logger = get_logger(__name__)
        self.analytics_dir = Path(analytics_dir)
        self.analytics_dir.mkdir(parents=True, exist_ok=True)
        
        self._records: List[QueryRecord] = []
        self._load_existing_records()
    
    def _load_existing_records(self) -> None:
        """Load existing query records"""
        records_file = self.analytics_dir / "query_records.jsonl"
        
        if records_file.exists():
            try:
                with open(records_file, 'r') as f:
                    for line in f:
                        data = json.loads(line)
                        record = QueryRecord(**data)
                        self._records.append(record)
                
                self.logger.info(f"Loaded {len(self._records)} existing records")
            except Exception as e:
                self.logger.warning(f"Failed to load records: {e}")
    
    def record_query(self,
                    query: str,
                    num_retrieved: int,
                    latency_ms: float,
                    model_used: str,
                    confidence_score: Optional[float] = None,
                    category_filters: Optional[List[str]] = None) -> None:
        """Record a user query"""
        record = QueryRecord(
            timestamp=datetime.now().isoformat(),
            query=query,
            num_retrieved=num_retrieved,
            latency_ms=latency_ms,
            model_used=model_used,
            confidence_score=confidence_score,
            category_filters=category_filters
        )
        
        self._records.append(record)
        self._persist_record(record)
    
    def _persist_record(self, record: QueryRecord) -> None:
        """Persist record to disk"""
        records_file = self.analytics_dir / "query_records.jsonl"
        
        try:
            with open(records_file, 'a') as f:
                f.write(json.dumps(asdict(record)) + "\\n")
        except Exception as e:
            self.logger.error(f"Failed to persist record: {e}")
    
    def get_statistics(self) -> Dict:
        """Get query statistics"""
        if not self._records:
            return {}
        
        latencies = [r.latency_ms for r in self._records]
        confidences = [r.confidence_score for r in self._records if r.confidence_score]
        
        return {
            "total_queries": len(self._records),
            "avg_latency_ms": sum(latencies) / len(latencies),
            "min_latency_ms": min(latencies),
            "max_latency_ms": max(latencies),
            "avg_confidence": sum(confidences) / len(confidences) if confidences else 0,
            "unique_models": len(set(r.model_used for r in self._records)),
            "date_range": {
                "start": self._records[0].timestamp,
                "end": self._records[-1].timestamp
            }
        }
    
    def get_top_queries(self, n: int = 10) -> List[Dict]:
        """Get most frequently asked queries"""
        query_counts = {}
        
        for record in self._records:
            query_counts[record.query] = query_counts.get(record.query, 0) + 1
        
        top_queries = sorted(
            query_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:n]
        
        return [{"query": q, "count": c} for q, c in top_queries]
    
    def generate_report(self) -> str:
        """Generate analytics report"""
        stats = self.get_statistics()
        top_queries = self.get_top_queries()
        
        report = f"""
        ╔════════════════════════════════════════════════════╗
        │              Query Analytics Report                │
        ╚════════════════════════════════════════════════════╝
        
        Summary:
        ────────
        Total Queries:       {stats.get('total_queries', 0)}
        Average Latency:     {stats.get('avg_latency_ms', 0):.2f}ms
        Max Latency:         {stats.get('max_latency_ms', 0):.2f}ms
        Average Confidence:  {stats.get('avg_confidence', 0):.2f}
        
        Top Queries:
        ────────────
        """
        
        for i, item in enumerate(top_queries, 1):
            report += f"\\n        {i}. {item['query']} ({item['count']} times)"
        
        return report


class PerformanceMonitor:
    """
    Monitor system performance metrics
    
    Purpose:
        - Track retrieval latency
        - Monitor embedding generation speed
        - Track LLM inference time
    """
    
    def __init__(self):
        self.logger = get_logger(__name__)
        self._metrics = {}
    
    def record_latency(self,
                      component: str,
                      latency_ms: float) -> None:
        """Record component latency"""
        if component not in self._metrics:
            self._metrics[component] = []
        
        self._metrics[component].append(latency_ms)
    
    def get_average_latency(self, component: str) -> float:
        """Get average latency for component"""
        if component not in self._metrics or not self._metrics[component]:
            return 0.0
        
        return sum(self._metrics[component]) / len(self._metrics[component])
    
    def get_performance_report(self) -> Dict:
        """Get performance metrics"""
        report = {}
        
        for component, latencies in self._metrics.items():
            if latencies:
                report[component] = {
                    "avg_ms": sum(latencies) / len(latencies),
                    "min_ms": min(latencies),
                    "max_ms": max(latencies),
                    "count": len(latencies)
                }
        
        return report
