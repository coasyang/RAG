"""
LangChain RAG System

A Retrieval-Augmented Generation system built with LangChain framework,
integrating Faiss vector database, BGE-M3 embedding model, 
Qwen3-0.6B language model, and BGE-reranker.
"""

__version__ = "0.1.0"
__author__ = "RAG System Team"

from .models import Document, QueryResponse, QueryConfig, SystemConfig
from .services import DocumentService, QueryService, ConfigService

__all__ = [
    "Document",
    "QueryResponse",
    "QueryConfig",
    "SystemConfig",
    "DocumentService",
    "QueryService",
    "ConfigService"
]