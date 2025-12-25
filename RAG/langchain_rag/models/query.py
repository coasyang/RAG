"""
Query-related data models for the RAG system.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Any
import uuid

from .document import Document


@dataclass
class QueryConfig:
    """
    Configuration for query processing.
    
    Attributes:
        max_documents: Maximum number of documents to retrieve
        rerank_top_k: Number of top documents to keep after reranking
        max_tokens: Maximum tokens for language model generation
        temperature: Temperature parameter for language model
        include_sources: Whether to include source documents in response
    """
    max_documents: int = 10
    rerank_top_k: int = 5
    max_tokens: int = 512
    temperature: float = 0.7
    include_sources: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "max_documents": self.max_documents,
            "rerank_top_k": self.rerank_top_k,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "include_sources": self.include_sources
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'QueryConfig':
        """Create config from dictionary."""
        return cls(
            max_documents=data.get("max_documents", 10),
            rerank_top_k=data.get("rerank_top_k", 5),
            max_tokens=data.get("max_tokens", 512),
            temperature=data.get("temperature", 0.7),
            include_sources=data.get("include_sources", True)
        )


@dataclass
class QueryResponse:
    """
    Response from a query to the RAG system.
    
    Attributes:
        query: Original query string
        answer: Generated answer
        sources: List of source documents used
        confidence_score: Confidence score of the answer
        processing_time: Time taken to process the query
        timestamp: When the query was processed
        query_id: Unique identifier for this query
    """
    query: str
    answer: str
    sources: List[Document] = field(default_factory=list)
    confidence_score: float = 0.0
    processing_time: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)
    query_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert response to dictionary."""
        return {
            "query_id": self.query_id,
            "query": self.query,
            "answer": self.answer,
            "sources": [doc.to_dict() for doc in self.sources],
            "confidence_score": self.confidence_score,
            "processing_time": self.processing_time,
            "timestamp": self.timestamp.isoformat()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'QueryResponse':
        """Create response from dictionary."""
        timestamp = datetime.fromisoformat(data["timestamp"]) if isinstance(data["timestamp"], str) else data["timestamp"]
        sources = [Document.from_dict(doc_data) for doc_data in data.get("sources", [])]
        
        return cls(
            query_id=data["query_id"],
            query=data["query"],
            answer=data["answer"],
            sources=sources,
            confidence_score=data.get("confidence_score", 0.0),
            processing_time=data.get("processing_time", 0.0),
            timestamp=timestamp
        )
    
    def __str__(self) -> str:
        """String representation of the query response."""
        return f"QueryResponse(query_id={self.query_id[:8]}..., answer_length={len(self.answer)}, sources={len(self.sources)})"