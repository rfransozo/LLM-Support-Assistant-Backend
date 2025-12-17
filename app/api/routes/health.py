"""Health check endpoint."""

from fastapi import APIRouter

router = APIRouter()


@router.get("/health")
async def health_check() -> dict:
    """Health check endpoint to verify the service is running."""
    return {
        "status": "healthy",
        "service": "llm-support-assistant",
        "version": "0.1.0",
    }

