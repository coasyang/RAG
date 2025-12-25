"""
BGE embedding model component with HTTP API integration.
Handles text embedding generation via HTTP interface.
"""

import json
import time
from typing import List, Optional, Dict, Any
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

from ..models.config import SystemConfig
from ..utils.logger import LoggerMixin
from ..utils.exceptions import EmbeddingError, ModelConnectionError


class BGEEmbeddingModelHTTP(LoggerMixin):
    """
    BGE embedding model that integrates with HTTP API.
    
    Features:
    - Batch processing for efficiency
    - HTTP API integration
    - Chinese and multilingual support
    - Connection pooling and retry mechanisms
    - Concurrent processing for large batches
    """
    
    def __init__(self, config: Optional[SystemConfig] = None):
        """
        Initialize the BGE embedding model.
        
        Args:
            config: System configuration containing API settings
        """
        from ..models.config import SystemConfig as Config
        
        self.config = config or Config()
        # TODO: 请修改为你自己的BGE嵌入模型HTTP接口地址
        self.api_url = self.config.embedding_api_url.rstrip('/')
        self.model_name = self.config.embedding_model_name
        self.batch_size = self.config.embedding_batch_size
        
        # API endpoints
        # Ollama使用 /api/embeddings 端点
        if "11434" in self.api_url or "ollama" in self.api_url.lower():
            self.embed_endpoint = f"{self.api_url}/api/embeddings"  # Ollama格式
        else:
            self.embed_endpoint = f"{self.api_url}/v1/embeddings"  # 标准格式
        
        # Session for connection pooling
        self.session = requests.Session()
        self.session.headers.update({
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        })
        
        # Thread safety
        self._lock = threading.Lock()
        
        self.log_info(f"BGEEmbeddingModelHTTP initialized with model: {self.model_name}")
        self.log_info(f"API URL: {self.api_url}")
        
        # Test connection on initialization
        self._test_connection()
    
    def _test_connection(self) -> None:
        """Test connection to embedding API."""
        try:
            # Ollama使用/api/tags端点检查
            if "11434" in self.api_url or "ollama" in self.api_url.lower():
                health_endpoint = f"{self.api_url}/api/tags"
            else:
                health_endpoint = f"{self.api_url}/health"
            
            response = self.session.get(health_endpoint, timeout=10)
            if response.status_code == 200:
                self.log_info("Successfully connected to embedding API")
            else:
                self.log_warning(f"Embedding API returned status {response.status_code}")
        except Exception as e:
            self.log_warning(f"Failed to connect to embedding API: {str(e)}")
            # Don't raise error, allow system to continue
    
    def embed_query(self, text: str) -> List[float]:
        """
        Generate embedding for a single query text.
        
        Args:
            text: Query text to embed
            
        Returns:
            List of embedding values
            
        Raises:
            EmbeddingError: If embedding generation fails
        """
        if not text or not text.strip():
            raise EmbeddingError("Empty text provided for embedding")
        
        try:
            self.log_debug(f"Generating embedding for query: {text[:50]}...")
            
            start_time = time.time()
            embedding = self._generate_single_embedding(text.strip())
            processing_time = time.time() - start_time
            
            self.log_debug(f"Query embedding generated in {processing_time:.3f}s, dimension: {len(embedding)}")
            return embedding
            
        except Exception as e:
            self.log_error(f"Failed to generate query embedding: {str(e)}", e)
            raise EmbeddingError(
                f"Query embedding generation failed: {str(e)}",
                model_name=self.model_name
            )
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple documents.
        
        Args:
            texts: List of document texts to embed
            
        Returns:
            List of embedding vectors
            
        Raises:
            EmbeddingError: If embedding generation fails
        """
        if not texts:
            return []
        
        # Filter out empty texts
        valid_texts = [text.strip() for text in texts if text and text.strip()]
        if not valid_texts:
            raise EmbeddingError("No valid texts provided for embedding")
        
        self.log_info(f"Generating embeddings for {len(valid_texts)} documents")
        
        try:
            start_time = time.time()
            
            if len(valid_texts) <= self.batch_size:
                # Process as single batch
                embeddings = self._process_batch(valid_texts)
            else:
                # Process in multiple batches
                embeddings = self._process_large_batch(valid_texts)
            
            processing_time = time.time() - start_time
            self.log_info(f"Generated {len(embeddings)} embeddings in {processing_time:.3f}s")
            
            return embeddings
            
        except Exception as e:
            self.log_error(f"Failed to generate document embeddings: {str(e)}", e)
            raise EmbeddingError(
                f"Document embedding generation failed: {str(e)}",
                model_name=self.model_name
            )
    
    def _generate_single_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text using HTTP API.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
            
        Raises:
            EmbeddingError: If API call fails
        """
        # Ollama API格式
        if "11434" in self.api_url or "ollama" in self.api_url.lower():
            payload = {
                "model": self.model_name,
                "prompt": text  # Ollama使用prompt字段
            }
        else:
            # 标准API格式
            payload = {
                "model": self.model_name,
                "input": text,
            }
        
        try:
            response = self.session.post(
                self.embed_endpoint,
                json=payload,
                timeout=30
            )
            
            if response.status_code != 200:
                raise EmbeddingError(
                    f"Embedding API returned status {response.status_code}: {response.text}",
                    model_name=self.model_name
                )
            
            result = response.json()
            
            # Ollama API响应格式: {"embedding": [...]}
            if "11434" in self.api_url or "ollama" in self.api_url.lower():
                if 'embedding' in result:
                    return result['embedding']
                else:
                    raise EmbeddingError(
                        f"Invalid Ollama response format: {result}",
                        model_name=self.model_name
                    )
            
            # 标准API响应格式
            # 格式1: {"data": [{"embedding": [...]}]}
            if 'data' in result and len(result['data']) > 0:
                return result['data'][0].get('embedding', [])
            
            # 格式2: {"embedding": [...]}
            if 'embedding' in result:
                return result['embedding']
            
            # 格式3: 直接返回数组
            if isinstance(result, list) and len(result) > 0:
                return result[0] if isinstance(result[0], list) else result
            
            raise EmbeddingError(
                f"Invalid response format from embedding API: {result}",
                model_name=self.model_name
            )
            
        except requests.exceptions.RequestException as e:
            raise EmbeddingError(
                f"Network error calling embedding API: {str(e)}",
                model_name=self.model_name
            )
        except json.JSONDecodeError as e:
            raise EmbeddingError(
                f"Invalid JSON response from embedding API: {str(e)}",
                model_name=self.model_name
            )
    
    def _process_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Process a batch of texts for embedding.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        embeddings = []
        
        for i, text in enumerate(texts):
            try:
                embedding = self._generate_single_embedding(text)
                embeddings.append(embedding)
                
                if (i + 1) % 10 == 0:
                    self.log_debug(f"Processed {i + 1}/{len(texts)} embeddings")
                    
            except Exception as e:
                self.log_error(f"Failed to embed text {i}: {str(e)}")
                # Continue with other texts, append zero vector as placeholder
                if embeddings:
                    zero_embedding = [0.0] * len(embeddings[0])
                else:
                    # Default dimension for BGE-M3
                    zero_embedding = [0.0] * 1024
                embeddings.append(zero_embedding)
        
        return embeddings
    
    def _process_large_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Process a large batch of texts using concurrent processing.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        all_embeddings = []
        
        # Split into smaller batches
        batches = [
            texts[i:i + self.batch_size] 
            for i in range(0, len(texts), self.batch_size)
        ]
        
        self.log_info(f"Processing {len(texts)} texts in {len(batches)} batches")
        
        # Process batches with limited concurrency
        max_workers = min(3, len(batches))
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_batch = {
                executor.submit(self._process_batch, batch): i 
                for i, batch in enumerate(batches)
            }
            
            batch_results = [None] * len(batches)
            
            for future in as_completed(future_to_batch):
                batch_idx = future_to_batch[future]
                try:
                    batch_embeddings = future.result()
                    batch_results[batch_idx] = batch_embeddings
                    self.log_debug(f"Completed batch {batch_idx + 1}/{len(batches)}")
                except Exception as e:
                    self.log_error(f"Batch {batch_idx} failed: {str(e)}")
                    batch_size = len(batches[batch_idx])
                    batch_results[batch_idx] = [[0.0] * 1024] * batch_size
        
        # Flatten results
        for batch_embeddings in batch_results:
            if batch_embeddings:
                all_embeddings.extend(batch_embeddings)
        
        return all_embeddings
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings produced by this model.
        
        Returns:
            Embedding dimension
        """
        # BGE-M3 produces 1024-dimensional embeddings
        # TODO: 请根据你使用的实际模型修改维度
        return 1024
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the embedding model.
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.model_name,
            "api_url": self.api_url,
            "embedding_dimension": self.get_embedding_dimension(),
            "batch_size": self.batch_size,
            "supports_chinese": True,
            "supports_multilingual": True
        }
    
    def close(self) -> None:
        """Close the session and clean up resources."""
        if hasattr(self, 'session'):
            self.session.close()
            self.log_info("BGEEmbeddingModelHTTP session closed")

