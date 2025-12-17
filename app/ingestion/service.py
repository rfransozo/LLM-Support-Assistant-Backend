"""Document ingestion service."""

import uuid
from datetime import datetime
from typing import Optional

from app.core.embeddings.base import BaseEmbeddings
from app.core.retriever.vector_store import ChromaVectorStore
from app.ingestion.chunker import TextChunker
from app.ingestion.loaders.factory import get_loader_for_file
from app.models.responses import DocumentInfo, DocumentUploadResponse


class IngestionService:
    """Service for ingesting documents into the vector store."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embeddings: BaseEmbeddings,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ):
        """
        Initialize the ingestion service.
        
        Args:
            vector_store: Vector store for storing chunks
            embeddings: Embeddings service (passed for consistency)
            chunk_size: Target chunk size in tokens
            chunk_overlap: Overlap between chunks in tokens
        """
        self.vector_store = vector_store
        self.embeddings = embeddings
        self.chunker = TextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    async def ingest_document(
        self,
        content: bytes,
        filename: str,
        content_type: Optional[str] = None,
    ) -> DocumentUploadResponse:
        """
        Ingest a document into the vector store.
        
        Args:
            content: Raw file content
            filename: Original filename
            content_type: MIME type (optional)
            
        Returns:
            DocumentUploadResponse with ingestion details
        """
        # Get appropriate loader
        loader = get_loader_for_file(filename)

        # Load document
        loaded_doc = loader.load(content, filename)

        # Chunk the document
        chunks = self.chunker.chunk_text(loaded_doc.content)

        if not chunks:
            return DocumentUploadResponse(
                document_id="",
                filename=filename,
                chunk_count=0,
                message="Document is empty or could not be processed",
            )

        # Generate document ID
        document_id = str(uuid.uuid4())

        # Extract chunk contents
        chunk_texts = [chunk.content for chunk in chunks]

        # Add to vector store
        await self.vector_store.add_chunks(
            chunks=chunk_texts,
            document_id=document_id,
            filename=filename,
            file_type=loaded_doc.file_type,
        )

        return DocumentUploadResponse(
            document_id=document_id,
            filename=filename,
            chunk_count=len(chunks),
            message=f"Successfully ingested {len(chunks)} chunks",
        )

    async def list_documents(
        self,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DocumentInfo]:
        """
        List all ingested documents.
        
        Args:
            limit: Maximum documents to return
            offset: Offset for pagination
            
        Returns:
            List of DocumentInfo objects
        """
        docs = await self.vector_store.list_documents(limit=limit, offset=offset)

        return [
            DocumentInfo(
                document_id=doc["document_id"],
                filename=doc["filename"],
                chunk_count=doc["chunk_count"],
                ingested_at=datetime.fromisoformat(doc["ingested_at"])
                if doc.get("ingested_at")
                else datetime.utcnow(),
                file_type=doc["file_type"],
            )
            for doc in docs
        ]

    async def delete_document(self, document_id: str) -> bool:
        """
        Delete a document from the vector store.
        
        Args:
            document_id: Document ID to delete
            
        Returns:
            True if document was deleted, False if not found
        """
        return await self.vector_store.delete_document(document_id)

    async def get_document(self, document_id: str) -> Optional[DocumentInfo]:
        """
        Get information about a specific document.
        
        Args:
            document_id: Document ID
            
        Returns:
            DocumentInfo or None if not found
        """
        doc = await self.vector_store.get_document_info(document_id)

        if not doc:
            return None

        return DocumentInfo(
            document_id=doc["document_id"],
            filename=doc["filename"],
            chunk_count=doc["chunk_count"],
            ingested_at=datetime.fromisoformat(doc["ingested_at"])
            if doc.get("ingested_at")
            else datetime.utcnow(),
            file_type=doc["file_type"],
        )

