# Evaluation Strategy

This document outlines the evaluation approach for the LLM Support Assistant.

## Overview

Evaluation is critical for ensuring the RAG system provides accurate, helpful responses.
We use a combination of offline and online metrics to assess quality.

## Offline Evaluation

### Retrieval Quality

Measure how well the retrieval system finds relevant documents.

#### Metrics

1. **Hit Rate (Recall@K)**
   - Definition: Percentage of queries where at least one relevant document is in top-K results
   - Target: > 80% at K=5
   - Measurement: Requires labeled test set with query-document relevance pairs

2. **Mean Reciprocal Rank (MRR)**
   - Definition: Average of 1/rank of first relevant document
   - Target: > 0.6
   - Higher MRR means relevant documents appear earlier in results

3. **Normalized Discounted Cumulative Gain (nDCG)**
   - Useful when documents have graded relevance (not just binary)

#### Test Set Creation

1. Sample 100-200 real user queries from logs
2. For each query, manually identify relevant documents
3. Store as JSON: `{"query": "...", "relevant_docs": ["doc_id_1", ...]}`

### Response Quality

Evaluate the quality of generated responses.

#### Manual Evaluation Checklist

For a sample of 50-100 queries, assess:

| Criterion | Score (1-5) | Description |
|-----------|-------------|-------------|
| Relevance | | Does the answer address the question? |
| Accuracy | | Is the information factually correct? |
| Completeness | | Does it cover all aspects of the question? |
| Clarity | | Is the answer easy to understand? |
| Groundedness | | Is the answer based on the provided context? |

#### Automated Checks

1. **Hallucination Detection**
   - Compare response content against retrieved chunks
   - Flag responses with claims not in context

2. **Response Length**
   - Track average response length
   - Flag unusually short or long responses

## Online Evaluation

### Operational Metrics

Track in production:

1. **Latency**
   - P50, P95, P99 latency
   - Target: P95 < 3 seconds

2. **Fallback Rate**
   - Percentage of queries using fallback
   - Target: < 5%

3. **Error Rate**
   - Percentage of failed queries
   - Target: < 1%

### Cost Tracking

1. **Cost per Query**
   - Track embedding + LLM costs
   - Set alerts for unusual spikes

2. **Token Usage**
   - Input vs output tokens
   - Identify optimization opportunities

### User Feedback (if available)

1. **Thumbs up/down** on responses
2. **Follow-up questions** (indicates incomplete answers)
3. **Escalation rate** to human support

## Evaluation Pipeline

### Weekly Review Process

1. Export metrics from `data/metrics/queries.jsonl`
2. Calculate aggregate statistics
3. Sample 10 queries for manual review
4. Document findings and action items

### Example Analysis Script

```python
import json
from pathlib import Path

def analyze_metrics(log_file: str):
    metrics = []
    with open(log_file) as f:
        for line in f:
            metrics.append(json.loads(line))
    
    total = len(metrics)
    fallback_count = sum(1 for m in metrics if m["fallback_used"])
    avg_latency = sum(m["total_latency_ms"] for m in metrics) / total
    total_cost = sum(m["cost_estimate"] for m in metrics)
    
    print(f"Total queries: {total}")
    print(f"Fallback rate: {fallback_count/total:.2%}")
    print(f"Avg latency: {avg_latency:.0f}ms")
    print(f"Total cost: ${total_cost:.4f}")
```

## Continuous Improvement

### A/B Testing Framework

For testing changes:

1. Route percentage of traffic to variant
2. Compare metrics between control and variant
3. Statistical significance testing before rollout

### Prompt Iteration

1. Document current prompts with version numbers
2. Test prompt changes on held-out test set
3. Track prompt performance over time

## Baseline Benchmarks

Establish baselines before making changes:

| Metric | Baseline | Target |
|--------|----------|--------|
| Retrieval Hit Rate | TBD | 80% |
| Response Accuracy | TBD | 90% |
| P95 Latency | TBD | 3000ms |
| Fallback Rate | TBD | 5% |
| Cost per Query | TBD | $0.005 |

## Tools and Infrastructure

### Recommended Tools

1. **Logging**: Python logging + JSON lines files
2. **Visualization**: Grafana or simple Python scripts
3. **Test Sets**: JSON files in `tests/fixtures/`

### Data Retention

- Keep metrics logs for 90 days
- Archive older data monthly
- Sample and store interesting edge cases

