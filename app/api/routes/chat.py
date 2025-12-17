"""Chat endpoint for RAG-powered queries."""

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_rag_pipeline
from app.core.rag.pipeline import RAGPipeline
from app.models.requests import ChatRequest
from app.models.responses import ChatResponse

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline),
) -> ChatResponse:
    """
    Process a user query using RAG pipeline.
    
    Retrieves relevant context from the vector store and generates
    a response using the configured LLM.
    """
    try:
        response = await rag_pipeline.process_query(
            query=request.query,
            max_tokens=request.max_tokens,
            include_sources=request.include_sources,
        )
        return response
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}",
        )

