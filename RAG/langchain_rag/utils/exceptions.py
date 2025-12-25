"""
Custom exceptions for the RAG system.
"""


class RAGException(Exception):
    """Base exception for RAG system errors."""
    
    def __init__(self, message: str, error_code: str = None, details: dict = None):
        super().__init__(message)
        self.message = message
        self.error_code = error_code or "RAG_ERROR"
        self.details = details or {}
    
    def to_dict(self) -> dict:
        """Convert exception to dictionary representation."""
        return {
            "error_type": self.__class__.__name__,
            "error_code": self.error_code,
            "message": self.message,
            "details": self.details
        }


class DocumentProcessingError(RAGException):
    """Exception raised during document processing."""
    
    def __init__(self, message: str, document_path: str = None, **kwargs):
        super().__init__(message, error_code="DOC_PROCESSING_ERROR", **kwargs)
        if document_path:
            self.details["document_path"] = document_path


class EmbeddingError(RAGException):
    """Exception raised during embedding generation."""
    
    def __init__(self, message: str, model_name: str = None, **kwargs):
        super().__init__(message, error_code="EMBEDDING_ERROR", **kwargs)
        if model_name:
            self.details["model_name"] = model_name


class RetrievalError(RAGException):
    """Exception raised during document retrieval."""
    
    def __init__(self, message: str, query: str = None, **kwargs):
        super().__init__(message, error_code="RETRIEVAL_ERROR", **kwargs)
        if query:
            self.details["query"] = query


class GenerationError(RAGException):
    """Exception raised during answer generation."""
    
    def __init__(self, message: str, model_name: str = None, **kwargs):
        super().__init__(message, error_code="GENERATION_ERROR", **kwargs)
        if model_name:
            self.details["model_name"] = model_name


class ConfigurationError(RAGException):
    """Exception raised for configuration-related errors."""
    
    def __init__(self, message: str, config_key: str = None, **kwargs):
        super().__init__(message, error_code="CONFIG_ERROR", **kwargs)
        if config_key:
            self.details["config_key"] = config_key


class VectorStoreError(RAGException):
    """Exception raised for vector store operations."""
    
    def __init__(self, message: str, operation: str = None, **kwargs):
        super().__init__(message, error_code="VECTOR_STORE_ERROR", **kwargs)
        if operation:
            self.details["operation"] = operation


class ModelConnectionError(RAGException):
    """Exception raised when unable to connect to models."""
    
    def __init__(self, message: str, api_url: str = None, model_name: str = None, **kwargs):
        super().__init__(message, error_code="MODEL_CONNECTION_ERROR", **kwargs)
        if api_url:
            self.details["api_url"] = api_url
        if model_name:
            self.details["model_name"] = model_name