"""
System configuration model for the RAG system.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import json
import os


@dataclass
class SystemConfig:
    """
    System configuration for the RAG system.
    
    Attributes:
        # Embedding model configuration
        embedding_model_name: Name of the embedding model
        embedding_api_url: Ollama API URL for embedding model
        embedding_batch_size: Batch size for embedding processing
        
        # Language model configuration  
        llm_model_name: Name of the language model
        llm_api_url: Ollama API URL for language model
        llm_max_tokens: Maximum tokens for generation
        llm_temperature: Temperature parameter
        
        # Reranker model configuration
        reranker_model_name: Name of the reranker model
        reranker_api_url: Ollama API URL for reranker model
        reranker_top_k: Number of documents to keep after reranking
        
        # Document chunking configuration
        chunk_size: Size of text chunks
        chunk_overlap: Overlap between chunks
        
        # Faiss configuration
        faiss_index_type: Type of Faiss index
        faiss_nlist: Number of clusters for IVF index
        faiss_index_path: Path to save/load Faiss index
        
        # System configuration
        log_level: Logging level
        max_concurrent_requests: Maximum concurrent requests
        cache_enabled: Whether to enable caching
    """
    # Embedding model configuration
    embedding_model_name: str = "bge-m3"  # TODO: 请修改为你自己的模型名称
    embedding_api_url: str = "http://localhost:8002"  # TODO: 请修改为你自己的BGE嵌入模型HTTP接口地址
    embedding_batch_size: int = 32
    
    # Language model configuration
    llm_model_name: str = "Qwen3-32B"  # TODO: 请修改为你自己的模型名称
    llm_api_url: str = "http://localhost:8000"  # TODO: 请修改为你自己的Qwen3-32B HTTP接口地址
    llm_api_key: str = ""  # TODO: 请修改为你自己的API Key
    llm_max_tokens: int = 2048
    llm_temperature: float = 0.7
    
    # Reranker model configuration
    reranker_model_name: str = "bge-reranker"  # TODO: 请修改为你自己的模型名称
    reranker_api_url: str = "http://localhost:8001"  # TODO: 请修改为你自己的BGE重排序模型HTTP接口地址
    reranker_top_k: int = 5
    
    # Document chunking configuration
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    # Milvus configuration
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_collection_name: str = "rag_documents"
    milvus_index_type: str = "IVF_FLAT"
    milvus_nlist: int = 1024
    
    # System configuration
    log_level: str = "INFO"
    max_concurrent_requests: int = 10
    cache_enabled: bool = True
    
    def validate(self) -> bool:
        """
        Validate the configuration parameters.
        
        Returns:
            True if configuration is valid, False otherwise
        """
        try:
            # Validate numeric parameters
            if self.embedding_batch_size <= 0:
                return False
            if self.llm_max_tokens <= 0:
                return False
            if not 0.0 <= self.llm_temperature <= 2.0:
                return False
            if self.reranker_top_k <= 0:
                return False
            if self.chunk_size <= 0:
                return False
            if self.chunk_overlap < 0:
                return False
            if self.milvus_nlist <= 0:
                return False
            if self.max_concurrent_requests <= 0:
                return False
                
            # Validate string parameters
            if not self.embedding_model_name.strip():
                return False
            if not self.llm_model_name.strip():
                return False
            if not self.reranker_model_name.strip():
                return False
                
            # Validate URLs
            if not self.embedding_api_url.startswith(('http://', 'https://')):
                return False
            if not self.llm_api_url.startswith(('http://', 'https://')):
                return False
            if not self.reranker_api_url.startswith(('http://', 'https://')):
                return False
                
            # Validate Milvus index type
            if self.milvus_index_type not in ["IVF_FLAT", "HNSW", "FLAT"]:
                return False
                
            # Validate log level
            if self.log_level not in ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]:
                return False
                
            return True
            
        except Exception:
            return False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            "embedding_model_name": self.embedding_model_name,
            "embedding_api_url": self.embedding_api_url,
            "embedding_batch_size": self.embedding_batch_size,
            "llm_model_name": self.llm_model_name,
            "llm_api_url": self.llm_api_url,
            "llm_api_key": self.llm_api_key,
            "llm_max_tokens": self.llm_max_tokens,
            "llm_temperature": self.llm_temperature,
            "reranker_model_name": self.reranker_model_name,
            "reranker_api_url": self.reranker_api_url,
            "reranker_top_k": self.reranker_top_k,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "milvus_host": self.milvus_host,
            "milvus_port": self.milvus_port,
            "milvus_collection_name": self.milvus_collection_name,
            "milvus_index_type": self.milvus_index_type,
            "milvus_nlist": self.milvus_nlist,
            "log_level": self.log_level,
            "max_concurrent_requests": self.max_concurrent_requests,
            "cache_enabled": self.cache_enabled
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SystemConfig':
        """Create configuration from dictionary."""
        return cls(**{k: v for k, v in data.items() if hasattr(cls, k)})
    
    def save_to_file(self, file_path: str) -> None:
        """Save configuration to JSON file."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load_from_file(cls, file_path: str) -> 'SystemConfig':
        """Load configuration from JSON file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    @classmethod
    def load_from_env(cls) -> 'SystemConfig':
        """Load configuration from environment variables."""
        config = cls()
        
        # Override with environment variables if they exist
        env_mappings = {
            'EMBEDDING_MODEL_NAME': 'embedding_model_name',
            'EMBEDDING_API_URL': 'embedding_api_url',
            'LLM_MODEL_NAME': 'llm_model_name',
            'LLM_API_URL': 'llm_api_url',
            'LLM_API_KEY': 'llm_api_key',
            'RERANKER_MODEL_NAME': 'reranker_model_name',
            'RERANKER_API_URL': 'reranker_api_url',
            'FAISS_INDEX_PATH': 'faiss_index_path',
            'LOG_LEVEL': 'log_level'
        }
        
        for env_var, attr_name in env_mappings.items():
            if env_var in os.environ:
                setattr(config, attr_name, os.environ[env_var])
        
        # Handle numeric environment variables
        numeric_mappings = {
            'EMBEDDING_BATCH_SIZE': ('embedding_batch_size', int),
            'LLM_MAX_TOKENS': ('llm_max_tokens', int),
            'LLM_TEMPERATURE': ('llm_temperature', float),
            'RERANKER_TOP_K': ('reranker_top_k', int),
            'CHUNK_SIZE': ('chunk_size', int),
            'CHUNK_OVERLAP': ('chunk_overlap', int),
            'FAISS_NLIST': ('faiss_nlist', int),
            'MAX_CONCURRENT_REQUESTS': ('max_concurrent_requests', int)
        }
        
        for env_var, (attr_name, type_func) in numeric_mappings.items():
            if env_var in os.environ:
                try:
                    setattr(config, attr_name, type_func(os.environ[env_var]))
                except ValueError:
                    pass  # Keep default value if conversion fails
        
        # Handle boolean environment variables
        if 'CACHE_ENABLED' in os.environ:
            config.cache_enabled = os.environ['CACHE_ENABLED'].lower() in ('true', '1', 'yes', 'on')
        
        return config