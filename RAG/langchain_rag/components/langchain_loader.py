"""
LangChain-based document loader component.
Integrates LangChain's document loading capabilities.
"""

from typing import List, Optional, Dict, Any
from pathlib import Path

try:
    from langchain_community.document_loaders import (
        TextLoader,
        PyPDFLoader,
        Docx2txtLoader,
        UnstructuredMarkdownLoader
    )
    from langchain_core.documents import Document as LangChainDocument
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False

from ..models.document import Document
from ..utils.logger import LoggerMixin
from ..utils.exceptions import DocumentProcessingError


class LangChainDocumentLoader(LoggerMixin):
    """
    Document loader using LangChain framework.
    
    Supports multiple document formats through LangChain loaders.
    """
    
    def __init__(self):
        """Initialize the LangChain document loader."""
        if not LANGCHAIN_AVAILABLE:
            raise DocumentProcessingError(
                "LangChain is required. Install with: pip install langchain langchain-community",
                document_path=""
            )
        
        self.log_info("LangChainDocumentLoader initialized")
    
    def load_document(
        self,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Document:
        """
        Load a document using LangChain loaders.
        
        Args:
            file_path: Path to the document file
            metadata: Optional metadata to attach
            
        Returns:
            Document object with extracted content
            
        Raises:
            DocumentProcessingError: If document loading fails
        """
        try:
            file_path_obj = Path(file_path)
            file_ext = file_path_obj.suffix.lower()
            
            self.log_info(f"Loading document with LangChain: {file_path} (type: {file_ext})")
            
            # Select appropriate loader based on file extension
            loader = self._get_loader(file_path, file_ext)
            
            if loader is None:
                raise DocumentProcessingError(
                    f"Unsupported file format: {file_ext}",
                    document_path=file_path
                )
            
            # Load document using LangChain
            langchain_docs = loader.load()
            
            # Combine all pages/chunks into single content
            content_parts = [doc.page_content for doc in langchain_docs]
            full_content = "\n\n".join(content_parts)
            
            # Prepare metadata
            doc_metadata = {
                "file_path": file_path,
                "file_name": file_path_obj.name,
                "file_type": file_ext,
                "file_size": file_path_obj.stat().st_size if file_path_obj.exists() else 0
            }
            
            # Merge LangChain metadata
            if langchain_docs:
                for key, value in langchain_docs[0].metadata.items():
                    if key not in doc_metadata:
                        doc_metadata[key] = value
            
            if metadata:
                doc_metadata.update(metadata)
            
            # Create document
            document = Document(
                content=full_content,
                source=file_path,
                metadata=doc_metadata
            )
            
            self.log_info(f"Document loaded successfully: {len(full_content)} characters extracted")
            return document
            
        except DocumentProcessingError:
            raise
        except Exception as e:
            self.log_error(f"Failed to load document {file_path}: {str(e)}", e)
            raise DocumentProcessingError(
                f"Document loading failed: {str(e)}",
                document_path=file_path
            )
    
    def validate_document(self, document: Document) -> bool:
        """
        Validate a document.
        
        Args:
            document: Document to validate
            
        Returns:
            True if document is valid, False otherwise
        """
        if not document:
            return False
        
        if not document.content or len(document.content.strip()) == 0:
            return False
        
        if not document.source:
            return False
        
        return True
    
    def _get_loader(self, file_path: str, file_ext: str):
        """
        Get appropriate LangChain loader for file type.
        
        Args:
            file_path: Path to file
            file_ext: File extension
            
        Returns:
            LangChain loader instance or None
        """
        try:
            if file_ext == '.txt':
                return TextLoader(file_path, encoding='utf-8')
            elif file_ext == '.pdf':
                return PyPDFLoader(file_path)
            elif file_ext in ['.docx', '.doc']:
                return Docx2txtLoader(file_path)
            elif file_ext in ['.md', '.markdown']:
                return UnstructuredMarkdownLoader(file_path)
            else:
                # Try text loader as fallback
                try:
                    return TextLoader(file_path, encoding='utf-8')
                except:
                    return None
        except Exception as e:
            self.log_warning(f"Failed to create loader for {file_ext}: {str(e)}")
            return None
    
    def load_multiple_documents(
        self,
        file_paths: List[str],
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Load multiple documents.
        
        Args:
            file_paths: List of file paths
            metadata: Optional metadata to attach to all documents
            
        Returns:
            List of Document objects
        """
        documents = []
        failed_files = []
        
        self.log_info(f"Loading {len(file_paths)} documents with LangChain")
        
        for file_path in file_paths:
            try:
                document = self.load_document(file_path, metadata)
                documents.append(document)
            except DocumentProcessingError as e:
                self.log_error(f"Failed to load document {file_path}: {e.message}")
                failed_files.append((file_path, str(e)))
                continue
        
        self.log_info(f"Successfully loaded {len(documents)} documents, {len(failed_files)} failed")
        
        if failed_files:
            self.log_warning(f"Failed files: {[f[0] for f in failed_files]}")
        
        return documents

