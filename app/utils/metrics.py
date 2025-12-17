"""Metrics collection for monitoring and cost tracking."""

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class QueryMetrics:
    """Metrics for a single query."""

    query_id: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    
    # Latency metrics (ms)
    retrieval_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    
    # Token usage
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    
    # Cost
    cost_estimate: float = 0.0
    
    # Status
    fallback_used: bool = False
    error: Optional[str] = None
    
    # Context
    model: str = ""
    chunks_retrieved: int = 0
    query_length: int = 0


class MetricsCollector:
    """
    Collector for query metrics.
    
    Provides simple file-based logging for metrics that can be
    analyzed for cost tracking and performance monitoring.
    """

    def __init__(
        self,
        log_file: Optional[str] = None,
        enable_logging: bool = True,
    ):
        """
        Initialize the metrics collector.
        
        Args:
            log_file: Path to metrics log file (JSON lines format)
            enable_logging: Whether to enable logging
        """
        self.enable_logging = enable_logging
        self.log_file = Path(log_file) if log_file else None
        
        # In-memory aggregates
        self._total_queries = 0
        self._total_tokens = 0
        self._total_cost = 0.0
        self._total_latency_ms = 0.0
        self._fallback_count = 0
        self._error_count = 0

    def record(self, metrics: QueryMetrics) -> None:
        """
        Record metrics for a query.
        
        Args:
            metrics: QueryMetrics to record
        """
        # Update aggregates
        self._total_queries += 1
        self._total_tokens += metrics.total_tokens
        self._total_cost += metrics.cost_estimate
        self._total_latency_ms += metrics.total_latency_ms
        
        if metrics.fallback_used:
            self._fallback_count += 1
        if metrics.error:
            self._error_count += 1

        # Log to file if enabled
        if self.enable_logging and self.log_file:
            self._write_to_file(metrics)

        # Also log to standard logger
        logger.info(
            f"Query {metrics.query_id}: "
            f"latency={metrics.total_latency_ms:.0f}ms, "
            f"tokens={metrics.total_tokens}, "
            f"cost=${metrics.cost_estimate:.6f}, "
            f"fallback={metrics.fallback_used}"
        )

    def _write_to_file(self, metrics: QueryMetrics) -> None:
        """Write metrics to JSON lines file."""
        try:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_file, "a") as f:
                f.write(json.dumps(asdict(metrics)) + "\n")
        except Exception as e:
            logger.error(f"Failed to write metrics: {e}")

    def get_summary(self) -> dict:
        """
        Get summary statistics.
        
        Returns:
            Dictionary with aggregate metrics
        """
        avg_latency = (
            self._total_latency_ms / self._total_queries
            if self._total_queries > 0
            else 0.0
        )
        
        return {
            "total_queries": self._total_queries,
            "total_tokens": self._total_tokens,
            "total_cost_usd": round(self._total_cost, 4),
            "average_latency_ms": round(avg_latency, 2),
            "fallback_rate": (
                self._fallback_count / self._total_queries
                if self._total_queries > 0
                else 0.0
            ),
            "error_rate": (
                self._error_count / self._total_queries
                if self._total_queries > 0
                else 0.0
            ),
        }

    def reset(self) -> None:
        """Reset aggregate counters."""
        self._total_queries = 0
        self._total_tokens = 0
        self._total_cost = 0.0
        self._total_latency_ms = 0.0
        self._fallback_count = 0
        self._error_count = 0


# Global metrics collector instance
_metrics_collector: Optional[MetricsCollector] = None


def get_metrics_collector() -> MetricsCollector:
    """Get the global metrics collector instance."""
    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = MetricsCollector(
            log_file="./data/metrics/queries.jsonl",
            enable_logging=True,
        )
    return _metrics_collector

