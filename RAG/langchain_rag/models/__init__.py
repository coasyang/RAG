"""
Data models for the RAG system.
"""

from .document import Document
from .query import QueryResponse, QueryConfig
from .config import SystemConfig

__all__ = [
    "Document",
    "QueryResponse", 
    "QueryConfig",
    "SystemConfig"
]