"""
Milvus vector store component for the RAG system.
Handles efficient vector storage and similarity search using Milvus.
"""

import time
from typing import List, Optional, Dict, Any, Tuple
import numpy as np

try:
    from pymilvus import (
        connections,
        Collection,
        FieldSchema,
        CollectionSchema,
        DataType,
        utility
    )
    MILVUS_AVAILABLE = True
except ImportError:
    MILVUS_AVAILABLE = False

from ..models.document import Document
from ..utils.logger import LoggerMixin
from ..utils.exceptions import VectorStoreError


class MilvusVectorStore(LoggerMixin):
    """
    Milvus-based vector store for efficient similarity search.
    
    Features:
    - High-performance vector search
    - Scalable storage
    - Persistent collections
    - Metadata filtering support
    """
    
    def __init__(
        self,
        collection_name: str = "rag_documents",
        embedding_dimension: int = 1024,
        host: str = "localhost",
        port: int = 19530,
        index_params: Optional[Dict] = None
    ):
        """
        Initialize the Milvus vector store.
        
        Args:
            collection_name: Name of the Milvus collection
            embedding_dimension: Dimension of embedding vectors
            host: Milvus server host
            port: Milvus server port
            index_params: Optional index parameters
        """
        if not MILVUS_AVAILABLE:
            raise VectorStoreError(
                "pymilvus is required. Install with: pip install pymilvus",
                operation="initialization"
            )
        
        self.collection_name = collection_name
        self.embedding_dimension = embedding_dimension
        self.host = host
        self.port = port
        self.index_params = index_params or {
            "metric_type": "L2",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 1024}
        }
        
        # Connect to Milvus
        self._connect()
        
        # Initialize or load collection
        self.collection = self._get_or_create_collection()
        
        self.log_info(f"MilvusVectorStore initialized: {collection_name}, dimension={embedding_dimension}")
    
    def _connect(self) -> None:
        """Connect to Milvus server."""
        try:
            connections.connect(
                alias="default",
                host=self.host,
                port=self.port
            )
            self.log_info(f"Connected to Milvus at {self.host}:{self.port}")
        except Exception as e:
            self.log_error(f"Failed to connect to Milvus: {str(e)}", e)
            raise VectorStoreError(
                f"Failed to connect to Milvus: {str(e)}",
                operation="connection"
            )
    
    def _get_or_create_collection(self) -> Collection:
        """
        Get existing collection or create a new one.
        
        Returns:
            Milvus Collection object
        """
        try:
            # Check if collection exists
            if utility.has_collection(self.collection_name):
                self.log_info(f"Loading existing collection: {self.collection_name}")
                collection = Collection(self.collection_name)
                collection.load()
                return collection
            
            # Create new collection
            self.log_info(f"Creating new collection: {self.collection_name}")
            
            # Define schema
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=200),
                FieldSchema(name="chunk_index", dtype=DataType.INT64),
                FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
                FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=500),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_dimension)
            ]
            
            schema = CollectionSchema(
                fields=fields,
                description="RAG document collection"
            )
            
            collection = Collection(
                name=self.collection_name,
                schema=schema
            )
            
            # Create index on embedding field
            index_params = {
                "metric_type": self.index_params.get("metric_type", "L2"),
                "index_type": self.index_params.get("index_type", "IVF_FLAT"),
                "params": self.index_params.get("params", {"nlist": 1024})
            }
            
            collection.create_index(
                field_name="embedding",
                index_params=index_params
            )
            
            collection.load()
            
            self.log_info(f"Collection {self.collection_name} created and loaded")
            return collection
            
        except Exception as e:
            self.log_error(f"Failed to get or create collection: {str(e)}", e)
            raise VectorStoreError(
                f"Failed to get or create collection: {str(e)}",
                operation="collection_creation"
            )
    
    def add_documents(
        self,
        documents: List[Document],
        embeddings: List[List[float]]
    ) -> List[int]:
        """
        Add documents with their embeddings to the vector store.
        
        Args:
            documents: List of documents to add
            embeddings: List of embedding vectors (must match documents)
            
        Returns:
            List of document IDs assigned to the documents
            
        Raises:
            VectorStoreError: If operation fails
        """
        if len(documents) != len(embeddings):
            raise VectorStoreError(
                f"Documents and embeddings count mismatch: {len(documents)} vs {len(embeddings)}",
                operation="add_documents"
            )
        
        if not documents:
            return []
        
        try:
            # Prepare data for insertion
            data = []
            for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
                # Validate embedding dimension
                if len(embedding) != self.embedding_dimension:
                    raise VectorStoreError(
                        f"Embedding dimension mismatch: expected {self.embedding_dimension}, got {len(embedding)}",
                        operation="add_documents"
                    )
                
                data.append({
                    "doc_id": doc.id,
                    "chunk_index": doc.metadata.get("chunk_index", i),
                    "content": doc.content,
                    "source": doc.source,
                    "embedding": embedding
                })
            
            # Insert data
            insert_result = self.collection.insert(data)
            self.collection.flush()
            
            # Get inserted IDs
            doc_ids = insert_result.primary_keys
            
            self.log_info(f"Added {len(documents)} documents to Milvus (IDs: {doc_ids[0]}..{doc_ids[-1]})")
            return doc_ids
            
        except Exception as e:
            self.log_error(f"Failed to add documents: {str(e)}", e)
            raise VectorStoreError(
                f"Failed to add documents: {str(e)}",
                operation="add_documents"
            )
    
    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 10,
        expr: Optional[str] = None
    ) -> List[Tuple[Document, float]]:
        """
        Search for similar documents using query embedding.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            expr: Optional filter expression
            
        Returns:
            List of tuples (document, similarity_score)
            
        Raises:
            VectorStoreError: If search fails
        """
        try:
            # Validate embedding dimension
            if len(query_embedding) != self.embedding_dimension:
                raise VectorStoreError(
                    f"Query embedding dimension mismatch: expected {self.embedding_dimension}, got {len(query_embedding)}",
                    operation="similarity_search"
                )
            
            # Prepare search parameters
            search_params = {
                "metric_type": self.index_params.get("metric_type", "L2"),
                "params": {"nprobe": 10}
            }
            
            # Search
            results = self.collection.search(
                data=[query_embedding],
                anns_field="embedding",
                param=search_params,
                limit=k,
                expr=expr,
                output_fields=["doc_id", "chunk_index", "content", "source"]
            )
            
            # Convert results to documents
            document_results = []
            for hit in results[0]:
                # Create document from result
                doc = Document(
                    id=str(hit.entity.get("doc_id", "")),
                    content=hit.entity.get("content", ""),
                    source=hit.entity.get("source", ""),
                    metadata={
                        "chunk_index": hit.entity.get("chunk_index", 0),
                        "distance": hit.distance
                    }
                )
                
                # Convert distance to similarity score (L2 distance: lower is better)
                similarity_score = 1.0 / (1.0 + hit.distance)
                
                document_results.append((doc, similarity_score))
            
            self.log_debug(f"Found {len(document_results)} similar documents")
            return document_results
            
        except Exception as e:
            self.log_error(f"Similarity search failed: {str(e)}", e)
            raise VectorStoreError(
                f"Similarity search failed: {str(e)}",
                operation="similarity_search"
            )
    
    def delete_documents(self, doc_ids: List[str], expr: Optional[str] = None) -> bool:
        """
        Delete documents from the vector store.
        
        Args:
            doc_ids: List of document IDs to delete
            expr: Optional filter expression (e.g., "doc_id in ['id1', 'id2']")
            
        Returns:
            True if deletion was successful
        """
        try:
            if expr is None and doc_ids:
                expr = f"doc_id in {doc_ids}"
            
            if expr:
                self.collection.delete(expr)
                self.collection.flush()
                self.log_info(f"Deleted documents matching expression: {expr}")
                return True
            else:
                self.log_warning("No deletion expression provided")
                return False
                
        except Exception as e:
            self.log_error(f"Document deletion failed: {str(e)}", e)
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store.
        
        Returns:
            Dictionary with statistics
        """
        try:
            stats = self.collection.num_entities
            return {
                "total_documents": stats,
                "embedding_dimension": self.embedding_dimension,
                "collection_name": self.collection_name,
                "index_type": self.index_params.get("index_type", "IVF_FLAT")
            }
        except Exception as e:
            self.log_error(f"Failed to get stats: {str(e)}", e)
            return {
                "total_documents": 0,
                "embedding_dimension": self.embedding_dimension,
                "collection_name": self.collection_name
            }
    
    def clear(self) -> None:
        """Clear all documents from the collection."""
        try:
            if utility.has_collection(self.collection_name):
                utility.drop_collection(self.collection_name)
                self.log_info(f"Dropped collection: {self.collection_name}")
            
            # Recreate collection
            self.collection = self._get_or_create_collection()
            self.log_info("Collection cleared and recreated")
            
        except Exception as e:
            self.log_error(f"Failed to clear collection: {str(e)}", e)

