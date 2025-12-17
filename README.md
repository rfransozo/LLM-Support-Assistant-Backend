# LLM Support Assistant Backend

Backend service integrating Large Language Models (LLMs) with Retrieval-Augmented Generation (RAG) to power a pragmatic customer support assistant.

## Overview
This project demonstrates **applied AI in a backend system**, focusing on robustness, cost control, and real-world constraints.

## Core Capabilities
- Document ingestion and indexing
- Vector-based retrieval
- Context-aware LLM responses
- Graceful fallback when LLMs fail

## Architecture
1. Ingest and chunk documents
2. Generate embeddings
3. Store vectors in a local vector database
4. Retrieve relevant context
5. Inject context into LLM prompts

## Tech Stack
- Python
- FastAPI
- LLM API
- FAISS or Chroma
- RAG architecture

## Design Decisions
- RAG instead of fine-tuning
- Stateless API design
- Explicit cost and latency considerations

## Limitations
- No model fine-tuning
- No advanced evaluation framework

## Trade-offs
- Accuracy vs latency
- Cost vs response quality

## Non-Goals
- Chatbot UI
- Autonomous agents

## Future Improvements
- Prompt evaluation
- Feedback-driven ranking