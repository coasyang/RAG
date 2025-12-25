"""
Document service for the RAG system.
Handles document upload, processing, and storage.
"""

import os
import time
from typing import List, Dict, Any, Optional
from pathlib import Path

from ..models.document import Document
from ..models.config import SystemConfig
from ..components.langchain_loader import LangChainDocumentLoader
from ..components.hanlp_splitter import HanLPTextSplitter, HanLPChunkConfig
from ..components.embedding_model_http import BGEEmbeddingModelHTTP
from ..components.milvus_store import MilvusVectorStore
from ..utils.logger import LoggerMixin
from ..utils.exceptions import DocumentProcessingError, VectorStoreError


class DocumentService(LoggerMixin):
    """
    Service for managing documents in the RAG system.
    
    Handles:
    - Document loading from various formats
    - Text chunking
    - Embedding generation
    - Vector store management
    """
    
    def __init__(self, config: Optional[SystemConfig] = None):
        """
        Initialize the document service.
        
        Args:
            config: Optional system configuration
        """
        # Get configuration
        if config is None:
            from ..services.config_service import ConfigService
            config_service = ConfigService()
            config = config_service.get_config()
        
        self.config = config
        
        # Initialize components
        self.document_loader = LangChainDocumentLoader()
        # 使用HanLP语义分割，块大小限制在50-4000字符
        self.text_splitter = HanLPTextSplitter(
            HanLPChunkConfig(
                min_chunk_size=50,
                max_chunk_size=4000,
                overlap_size=min(100, self.config.chunk_overlap)
            )
        )
        self.embedding_model = BGEEmbeddingModelHTTP(config)
        self.vector_store = MilvusVectorStore(
            collection_name=self.config.milvus_collection_name,
            embedding_dimension=self.embedding_model.get_embedding_dimension(),
            host=self.config.milvus_host,
            port=self.config.milvus_port,
            index_params={
                "metric_type": "L2",
                "index_type": self.config.milvus_index_type,
                "params": {"nlist": self.config.milvus_nlist}
            }
        )
        
        # Document registry (maps document IDs to metadata)
        self._document_registry: Dict[str, Dict[str, Any]] = {}
        
        self.log_info("DocumentService initialized")
    
    def upload_document(
        self,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Upload and process a document.
        
        Args:
            file_path: Path to the document file
            metadata: Optional metadata to attach
            
        Returns:
            Document ID
            
        Raises:
            DocumentProcessingError: If upload/processing fails
        """
        try:
            self.log_info(f"Uploading document: {file_path}")
            
            # Load document
            document = self.document_loader.load_document(file_path, metadata)
            
            # Process document (chunk, embed, store)
            doc_id = self.process_document(document)
            
            self.log_info(f"Document uploaded successfully: {doc_id}")
            return doc_id
            
        except Exception as e:
            self.log_error(f"Document upload failed: {str(e)}", e)
            raise DocumentProcessingError(
                f"Document upload failed: {str(e)}",
                document_path=file_path
            )
    
    def process_document(self, document: Document) -> str:
        """
        Process a document: chunk, embed, and store in vector database.
        
        Args:
            document: Document to process
            
        Returns:
            Document ID
            
        Raises:
            DocumentProcessingError: If processing fails
        """
        try:
            start_time = time.time()
            
            self.log_info(f"Processing document: {document.id}")
            
            # Validate document
            if not self.document_loader.validate_document(document):
                raise DocumentProcessingError(
                    "Document validation failed",
                    document_path=document.source
                )
            
            # Split document into chunks
            self.log_info("Splitting document into chunks...")
            chunks = self.text_splitter.split_documents([document])
            self.log_info(f"Document split into {len(chunks)} chunks")
            
            if not chunks:
                raise DocumentProcessingError(
                    "No chunks created from document",
                    document_path=document.source
                )
            
            # Generate embeddings for chunks
            self.log_info("Generating embeddings...")
            chunk_texts = [chunk.content for chunk in chunks]
            embeddings = self.embedding_model.embed_documents(chunk_texts)
            self.log_info(f"Generated {len(embeddings)} embeddings")
            
            # Store in vector database
            self.log_info("Storing in vector database...")
            doc_ids = self.vector_store.add_documents(chunks, embeddings)
            self.log_info(f"Stored {len(doc_ids)} chunks in vector database")
            
            # Register document
            processing_time = time.time() - start_time
            self._document_registry[document.id] = {
                "source": document.source,
                "metadata": document.metadata,
                "chunk_count": len(chunks),
                "chunk_ids": doc_ids,
                "processing_time": processing_time,
                "created_at": document.created_at.isoformat()
            }
            
            # Milvus automatically persists, no need to save
            
            self.log_info(f"Document processed successfully in {processing_time:.3f}s")
            return document.id
            
        except DocumentProcessingError:
            raise
        except Exception as e:
            self.log_error(f"Document processing failed: {str(e)}", e)
            raise DocumentProcessingError(
                f"Document processing failed: {str(e)}",
                document_path=document.source if document else "unknown"
            )
    
    def delete_document(self, document_id: str) -> bool:
        """
        Delete a document and its chunks from the system.
        
        Args:
            document_id: ID of document to delete
            
        Returns:
            True if deletion was successful
        """
        try:
            if document_id not in self._document_registry:
                self.log_warning(f"Document {document_id} not found in registry")
                return False
            
            # Get chunk IDs
            chunk_ids = self._document_registry[document_id].get("chunk_ids", [])
            
            # Delete chunks from vector store
            deleted_count = 0
            for chunk_id in chunk_ids:
                if self.vector_store.delete_document(chunk_id):
                    deleted_count += 1
            
            # Remove from registry
            del self._document_registry[document_id]
            
            # Milvus automatically persists, no need to save
            
            self.log_info(f"Deleted document {document_id} ({deleted_count} chunks)")
            return True
            
        except Exception as e:
            self.log_error(f"Document deletion failed: {str(e)}", e)
            return False
    
    def list_documents(self) -> List[Dict[str, Any]]:
        """
        List all documents in the system.
        
        Returns:
            List of document information dictionaries
        """
        documents = []
        for doc_id, info in self._document_registry.items():
            documents.append({
                "id": doc_id,
                "source": info.get("source", ""),
                "metadata": info.get("metadata", {}),
                "chunk_count": info.get("chunk_count", 0),
                "created_at": info.get("created_at", ""),
                "processing_time": info.get("processing_time", 0.0)
            })
        
        return documents
    
    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        """
        Get information about a specific document.
        
        Args:
            document_id: Document ID
            
        Returns:
            Document information dictionary or None if not found
        """
        if document_id in self._document_registry:
            info = self._document_registry[document_id].copy()
            info["id"] = document_id
            return info
        return None
    
    def get_vector_store_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store.
        
        Returns:
            Dictionary with statistics
        """
        return self.vector_store.get_stats()
    
    def batch_upload_documents(
        self,
        file_paths: List[str],
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[str]:
        """
        Upload and process multiple documents.
        
        Args:
            file_paths: List of file paths
            metadata: Optional metadata to attach to all documents
            
        Returns:
            List of document IDs
        """
        doc_ids = []
        failed_files = []
        
        self.log_info(f"Batch uploading {len(file_paths)} documents")
        
        for file_path in file_paths:
            try:
                doc_id = self.upload_document(file_path, metadata)
                doc_ids.append(doc_id)
            except Exception as e:
                self.log_error(f"Failed to upload {file_path}: {str(e)}")
                failed_files.append((file_path, str(e)))
        
        self.log_info(f"Batch upload completed: {len(doc_ids)} succeeded, {len(failed_files)} failed")
        
        if failed_files:
            self.log_warning(f"Failed files: {[f[0] for f in failed_files]}")
        
        return doc_ids
    
    def rebuild_index(self) -> bool:
        """
        Rebuild the vector index (useful after deletions).
        
        Returns:
            True if rebuild was successful
        """
        try:
            self.log_info("Rebuilding vector index...")
            # Milvus handles indexing automatically, just ensure collection is loaded
            self.vector_store.collection.load()
            self.log_info("Vector index ready")
            return True
        except Exception as e:
            self.log_error(f"Index rebuild failed: {str(e)}", e)
            return False
