"""ChromaDB vector store implementation."""

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.embeddings.base import BaseEmbeddings


@dataclass
class RetrievedChunk:
    """A retrieved chunk from the vector store."""

    content: str
    document_id: str
    chunk_id: str
    relevance_score: float
    metadata: dict


class ChromaVectorStore:
    """ChromaDB wrapper for document storage and retrieval."""

    COLLECTION_NAME = "support_documents"

    def __init__(
        self,
        persist_directory: str,
        embeddings: BaseEmbeddings,
    ):
        """
        Initialize ChromaDB vector store.
        
        Args:
            persist_directory: Directory to persist the database
            embeddings: Embeddings service for generating vectors
        """
        self.persist_directory = persist_directory
        self.embeddings = embeddings

        # Ensure directory exists
        os.makedirs(persist_directory, exist_ok=True)

        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"description": "Customer support documents"},
        )

    async def add_chunks(
        self,
        chunks: list[str],
        document_id: str,
        filename: str,
        file_type: str,
    ) -> list[str]:
        """
        Add document chunks to the vector store.
        
        Args:
            chunks: List of text chunks
            document_id: Unique document identifier
            filename: Original filename
            file_type: Document file type
            
        Returns:
            List of chunk IDs
        """
        if not chunks:
            return []

        # Generate embeddings for all chunks
        embeddings = await self.embeddings.embed_texts(chunks)

        # Prepare data for ChromaDB
        chunk_ids = [f"{document_id}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "document_id": document_id,
                "filename": filename,
                "file_type": file_type,
                "chunk_index": i,
                "ingested_at": datetime.utcnow().isoformat(),
            }
            for i in range(len(chunks))
        ]

        # Add to collection
        self.collection.add(
            ids=chunk_ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )

        return chunk_ids

    async def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> list[RetrievedChunk]:
        """
        Search for relevant chunks.
        
        Args:
            query: Search query
            top_k: Number of results to return
            score_threshold: Minimum similarity score (0-1)
            
        Returns:
            List of retrieved chunks sorted by relevance
        """
        # Generate query embedding
        query_embedding = await self.embeddings.embed_text(query)

        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        # Process results
        chunks = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                # ChromaDB returns L2 distance, convert to similarity score
                # Lower distance = higher similarity
                distance = results["distances"][0][i] if results["distances"] else 0
                # Convert L2 distance to similarity score (0-1 range approximation)
                similarity = 1 / (1 + distance)

                if similarity >= score_threshold:
                    metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                    chunk_id = results["ids"][0][i] if results["ids"] else f"unknown_{i}"

                    chunks.append(
                        RetrievedChunk(
                            content=doc,
                            document_id=metadata.get("document_id", "unknown"),
                            chunk_id=chunk_id,
                            relevance_score=similarity,
                            metadata=metadata,
                        )
                    )

        # Sort by relevance score (highest first)
        chunks.sort(key=lambda x: x.relevance_score, reverse=True)
        return chunks

    async def delete_document(self, document_id: str) -> bool:
        """
        Delete all chunks for a document.
        
        Args:
            document_id: Document ID to delete
            
        Returns:
            True if chunks were deleted, False if none found
        """
        # Find all chunks for this document
        results = self.collection.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )

        if not results["ids"]:
            return False

        # Delete chunks
        self.collection.delete(ids=results["ids"])
        return True

    async def get_document_info(self, document_id: str) -> Optional[dict]:
        """
        Get information about a document.
        
        Args:
            document_id: Document ID
            
        Returns:
            Document info dict or None if not found
        """
        results = self.collection.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )

        if not results["ids"]:
            return None

        # Get metadata from first chunk
        metadata = results["metadatas"][0] if results["metadatas"] else {}
        return {
            "document_id": document_id,
            "filename": metadata.get("filename", "unknown"),
            "file_type": metadata.get("file_type", "unknown"),
            "chunk_count": len(results["ids"]),
            "ingested_at": metadata.get("ingested_at"),
        }

    async def list_documents(
        self,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict]:
        """
        List all unique documents in the store.
        
        Args:
            limit: Maximum documents to return
            offset: Offset for pagination
            
        Returns:
            List of document info dicts
        """
        # Get all items to find unique documents
        results = self.collection.get(include=["metadatas"])

        if not results["metadatas"]:
            return []

        # Group by document_id
        documents = {}
        for metadata in results["metadatas"]:
            doc_id = metadata.get("document_id")
            if doc_id and doc_id not in documents:
                documents[doc_id] = {
                    "document_id": doc_id,
                    "filename": metadata.get("filename", "unknown"),
                    "file_type": metadata.get("file_type", "unknown"),
                    "chunk_count": 0,
                    "ingested_at": metadata.get("ingested_at"),
                }
            if doc_id:
                documents[doc_id]["chunk_count"] += 1

        # Apply pagination
        doc_list = list(documents.values())
        return doc_list[offset : offset + limit]

    def get_collection_stats(self) -> dict:
        """Get statistics about the collection."""
        return {
            "total_chunks": self.collection.count(),
            "collection_name": self.COLLECTION_NAME,
        }

