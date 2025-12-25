"""
Query service for the RAG system.
Handles query processing, retrieval, and answer generation.
"""

import time
from typing import List, Optional
from datetime import datetime

from ..models.query import QueryResponse, QueryConfig
from ..models.document import Document
from ..models.config import SystemConfig
from ..components.embedding_model_http import BGEEmbeddingModelHTTP
from ..components.milvus_store import MilvusVectorStore
from ..components.reranker_http import BGERerankerHTTP
from ..components.language_model_http import QwenLanguageModelHTTP
from ..services.config_service import ConfigService
from ..services.document_service import DocumentService
from ..utils.logger import LoggerMixin
from ..utils.exceptions import RetrievalError, GenerationError


class QueryService(LoggerMixin):
    """
    Service for processing queries in the RAG system.
    
    Handles:
    - Query embedding
    - Vector similarity search
    - Document reranking
    - Answer generation
    """
    
    def __init__(
        self,
        document_service: Optional[DocumentService] = None,
        config: Optional[SystemConfig] = None
    ):
        """
        Initialize the query service.
        
        Args:
            document_service: Optional document service (will create if not provided)
            config: Optional system configuration
        """
        # Get configuration
        if config is None:
            config_service = ConfigService()
            config = config_service.get_config()
        
        self.config = config
        
        # Initialize or use provided document service
        if document_service is None:
            self.document_service = DocumentService(config)
        else:
            self.document_service = document_service
        
        # Get components from document service
        self.embedding_model = self.document_service.embedding_model
        self.vector_store = self.document_service.vector_store
        
        # Initialize reranker and language model
        self.reranker = BGERerankerHTTP(config)
        self.language_model = QwenLanguageModelHTTP(config)
        
        # Query history
        self._query_history: List[QueryResponse] = []
        
        self.log_info("QueryService initialized")
    
    def answer_query(
        self,
        query: str,
        config: Optional[QueryConfig] = None
    ) -> QueryResponse:
        """
        Answer a query using RAG pipeline.
        
        Args:
            query: Query string
            config: Optional query configuration
            
        Returns:
            QueryResponse with answer and sources
            
        Raises:
            RetrievalError: If retrieval fails
            GenerationError: If generation fails
        """
        if not query or not query.strip():
            raise RetrievalError("Empty query provided", query=query)
        
        query_config = config or QueryConfig()
        start_time = time.time()
        
        try:
            self.log_info(f"Processing query: {query[:100]}...")
            
            # Step 1: Generate query embedding
            self.log_debug("Generating query embedding...")
            query_embedding = self.embedding_model.embed_query(query)
            
            # Step 2: Retrieve similar documents
            self.log_debug(f"Retrieving top {query_config.max_documents} documents...")
            retrieved_docs = self.vector_store.similarity_search(
                query_embedding,
                k=query_config.max_documents
            )
            
            if not retrieved_docs:
                self.log_warning("No documents retrieved, generating answer without context")
                answer = self.language_model.generate(
                    query,
                    context=None
                )
                sources = []
                confidence = 0.0
            else:
                # Extract documents and scores
                documents = [doc for doc, score in retrieved_docs]
                initial_scores = [score for doc, score in retrieved_docs]
                
                # Step 3: Rerank documents
                self.log_debug(f"Reranking {len(documents)} documents...")
                reranked_docs = self.reranker.rerank(
                    query,
                    documents,
                    top_k=query_config.rerank_top_k
                )
                
                # Extract reranked documents
                reranked_documents = [doc for doc, score in reranked_docs]
                rerank_scores = [score for doc, score in reranked_docs]
                
                # Step 4: Build context from top documents
                context = self._build_context(reranked_documents)
                
                # Step 5: Generate answer
                self.log_debug("Generating answer...")
                answer = self.language_model.generate(
                    query,
                    max_tokens=query_config.max_tokens,
                    temperature=query_config.temperature,
                    context=context
                )
                
                # Calculate confidence score (average of rerank scores)
                confidence = sum(rerank_scores) / len(rerank_scores) if rerank_scores else 0.0
                
                # Prepare sources
                if query_config.include_sources:
                    sources = reranked_documents
                else:
                    sources = []
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Create response
            response = QueryResponse(
                query=query,
                answer=answer,
                sources=sources,
                confidence_score=confidence,
                processing_time=processing_time
            )
            
            # Store in history
            self._query_history.append(response)
            
            self.log_info(f"Query processed in {processing_time:.3f}s, confidence: {confidence:.3f}")
            
            return response
            
        except RetrievalError:
            raise
        except GenerationError:
            raise
        except Exception as e:
            self.log_error(f"Query processing failed: {str(e)}", e)
            raise RetrievalError(
                f"Query processing failed: {str(e)}",
                query=query
            )
    
    def _build_context(self, documents: List[Document], max_length: int = 3000) -> str:
        """
        Build context string from documents.
        
        Args:
            documents: List of documents
            max_length: Maximum context length in characters
            
        Returns:
            Context string
        """
        context_parts = []
        current_length = 0
        
        for i, doc in enumerate(documents):
            # Add document content
            doc_text = doc.content.strip()
            
            # Truncate if needed
            if current_length + len(doc_text) > max_length:
                remaining = max_length - current_length
                if remaining > 100:  # Only add if there's meaningful space
                    doc_text = doc_text[:remaining] + "..."
                else:
                    break
            
            # Add source information
            source_info = f"[来源: {doc.source}]" if doc.source else ""
            context_parts.append(f"{source_info}\n{doc_text}")
            current_length += len(doc_text) + len(source_info) + 2
            
            if current_length >= max_length:
                break
        
        return "\n\n---\n\n".join(context_parts)
    
    def get_query_history(self, user_id: Optional[str] = None, limit: int = 100) -> List[QueryResponse]:
        """
        Get query history.
        
        Args:
            user_id: Optional user ID (not used in current implementation)
            limit: Maximum number of queries to return
            
        Returns:
            List of query responses
        """
        # Return recent queries
        return self._query_history[-limit:] if limit > 0 else self._query_history
    
    def clear_history(self) -> None:
        """Clear query history."""
        self._query_history.clear()
        self.log_info("Query history cleared")
    
    def search_documents(
        self,
        query: str,
        k: int = 10,
        rerank: bool = True
    ) -> List[Document]:
        """
        Search for documents without generating an answer.
        
        Args:
            query: Query string
            k: Number of documents to retrieve
            rerank: Whether to rerank results
            
        Returns:
            List of documents
        """
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.embed_query(query)
            
            # Retrieve documents
            retrieved_docs = self.vector_store.similarity_search(query_embedding, k=k)
            
            if not retrieved_docs:
                return []
            
            documents = [doc for doc, score in retrieved_docs]
            
            # Rerank if requested
            if rerank and len(documents) > 1:
                reranked_docs = self.reranker.rerank(query, documents, top_k=k)
                documents = [doc for doc, score in reranked_docs]
            
            return documents
            
        except Exception as e:
            self.log_error(f"Document search failed: {str(e)}", e)
            return []
    
    def get_system_stats(self) -> dict:
        """
        Get system statistics.
        
        Returns:
            Dictionary with system statistics
        """
        vector_stats = self.vector_store.get_stats()
        
        return {
            "vector_store": vector_stats,
            "total_queries": len(self._query_history),
            "embedding_model": self.embedding_model.get_model_info(),
            "reranker": self.reranker.get_model_info(),
            "language_model": self.language_model.get_model_info()
        }
