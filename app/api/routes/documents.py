"""Document management endpoints."""

from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.api.dependencies import get_ingestion_service
from app.ingestion.service import IngestionService
from app.models.responses import DocumentInfo, DocumentListResponse, DocumentUploadResponse

router = APIRouter()


@router.post("/documents", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> DocumentUploadResponse:
    """
    Upload and ingest a document into the vector store.
    
    Supported formats: .txt, .md, .pdf, .html
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    # Validate file extension
    valid_extensions = {".txt", ".md", ".pdf", ".html", ".htm"}
    file_ext = "." + file.filename.split(".")[-1].lower() if "." in file.filename else ""
    
    if file_ext not in valid_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported: {', '.join(valid_extensions)}",
        )

    try:
        content = await file.read()
        result = await ingestion_service.ingest_document(
            content=content,
            filename=file.filename,
            content_type=file.content_type,
        )
        return result
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error ingesting document: {str(e)}",
        )


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(
    limit: int = 100,
    offset: int = 0,
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> DocumentListResponse:
    """List all ingested documents."""
    try:
        documents = await ingestion_service.list_documents(limit=limit, offset=offset)
        return DocumentListResponse(
            documents=documents,
            total=len(documents),
            limit=limit,
            offset=offset,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error listing documents: {str(e)}",
        )


@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> dict:
    """Delete a document from the vector store."""
    try:
        success = await ingestion_service.delete_document(document_id)
        if not success:
            raise HTTPException(status_code=404, detail="Document not found")
        return {"status": "deleted", "document_id": document_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error deleting document: {str(e)}",
        )

