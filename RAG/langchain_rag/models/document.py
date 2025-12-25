"""
Document data model for the RAG system.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Any, Optional, List
import uuid
import json


@dataclass
class Document:
    """
    Represents a document in the RAG system.
    
    Attributes:
        id: Unique identifier for the document
        content: Text content of the document
        metadata: Additional metadata about the document
        source: Source path or identifier of the document
        created_at: Timestamp when the document was created
        embedding: Optional vector embedding of the document
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    content: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    source: str = ""
    created_at: datetime = field(default_factory=datetime.now)
    embedding: Optional[List[float]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert document to dictionary representation."""
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata,
            "source": self.source,
            "created_at": self.created_at.isoformat(),
            "embedding": self.embedding
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Document':
        """Create document from dictionary representation."""
        created_at = datetime.fromisoformat(data["created_at"]) if isinstance(data["created_at"], str) else data["created_at"]
        
        return cls(
            id=data["id"],
            content=data["content"],
            metadata=data.get("metadata", {}),
            source=data.get("source", ""),
            created_at=created_at,
            embedding=data.get("embedding")
        )
    
    def to_json(self) -> str:
        """Convert document to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'Document':
        """Create document from JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)
    
    def __len__(self) -> int:
        """Return the length of the document content."""
        return len(self.content)
    
    def __str__(self) -> str:
        """String representation of the document."""
        return f"Document(id={self.id[:8]}..., content_length={len(self.content)}, source={self.source})"