"""
BGE-reranker component with HTTP API integration.
Handles reranking of retrieved documents via HTTP interface.
"""

import json
import time
from typing import List, Dict, Any, Tuple
import requests

from ..models.document import Document
from ..models.config import SystemConfig
from ..utils.logger import LoggerMixin
from ..utils.exceptions import RAGException


class BGERerankerHTTP(LoggerMixin):
    """
    BGE-reranker for improving retrieval relevance via HTTP API.
    
    Features:
    - Query-document pair scoring
    - Top-k selection
    - Batch processing support
    - HTTP API integration
    """
    
    def __init__(self, config: SystemConfig = None):
        """
        Initialize the BGE-reranker.
        
        Args:
            config: System configuration containing API settings
        """
        from ..models.config import SystemConfig as Config
        
        self.config = config or Config()
        # TODO: 请修改为你自己的BGE重排序模型HTTP接口地址
        self.api_url = self.config.reranker_api_url.rstrip('/')
        self.model_name = self.config.reranker_model_name
        self.top_k = self.config.reranker_top_k
        
        # API endpoint
        # Ollama重排序可能需要使用embedding接口，这里先使用标准格式
        # 注意：Ollama可能不支持直接的重排序接口，可能需要使用embedding计算相似度
        if "11434" in self.api_url or "ollama" in self.api_url.lower():
            # Ollama可能没有专门的rerank接口，使用embedding接口
            self.rerank_endpoint = f"{self.api_url}/api/embeddings"
        else:
            self.rerank_endpoint = f"{self.api_url}/v1/rerank"  # 标准格式
        
        # Session for connection pooling
        self.session = requests.Session()
        self.session.headers.update({
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        })
        
        self.log_info(f"BGERerankerHTTP initialized with model: {self.model_name}")
        self.log_info(f"API URL: {self.api_url}")
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = None
    ) -> List[Tuple[Document, float]]:
        """
        Rerank documents based on query relevance.
        
        Args:
            query: Query string
            documents: List of documents to rerank
            top_k: Number of top documents to return (uses config default if None)
            
        Returns:
            List of tuples (document, relevance_score) sorted by relevance
        """
        if not documents:
            return []
        
        top_k = top_k or self.top_k
        top_k = min(top_k, len(documents))
        
        try:
            self.log_debug(f"Reranking {len(documents)} documents for query: {query[:50]}...")
            
            start_time = time.time()
            
            # Prepare document texts
            doc_texts = [doc.content for doc in documents]
            
            # Call reranker API
            scores = self._compute_scores(query, doc_texts)
            
            # Pair documents with scores
            doc_scores = list(zip(documents, scores))
            
            # Sort by score (descending)
            doc_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Return top-k
            results = doc_scores[:top_k]
            
            processing_time = time.time() - start_time
            self.log_info(f"Reranked {len(documents)} documents in {processing_time:.3f}s, returning top {len(results)}")
            
            return results
            
        except Exception as e:
            self.log_error(f"Reranking failed: {str(e)}", e)
            # Fallback: return original documents with default scores
            return [(doc, 0.5) for doc in documents[:top_k]]
    
    def _compute_scores(
        self,
        query: str,
        documents: List[str]
    ) -> List[float]:
        """
        Compute relevance scores for query-document pairs.
        
        Args:
            query: Query string
            documents: List of document texts
            
        Returns:
            List of relevance scores
        """
        try:
            # TODO: 请根据你的实际API接口格式修改请求体
            payload = {
                "model": self.model_name,
                "query": query,
                "documents": documents,
                "top_n": len(documents)  # 返回所有文档的分数
            }
            
            response = self.session.post(
                self.rerank_endpoint,
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                
                # TODO: 请根据你的实际API响应格式修改解析逻辑
                # 常见格式1: {"results": [{"index": 0, "relevance_score": 0.95}, ...]}
                if 'results' in result:
                    # Sort by index to match input order
                    sorted_results = sorted(result['results'], key=lambda x: x.get('index', 0))
                    return [r.get('relevance_score', 0.5) for r in sorted_results]
                
                # 常见格式2: {"scores": [0.95, 0.87, ...]}
                if 'scores' in result:
                    return result['scores']
                
                # 常见格式3: 直接返回分数数组
                if isinstance(result, list):
                    return [r.get('score', 0.5) if isinstance(r, dict) else r for r in result]
            
            # Fallback: use simple text matching score
            self.log_warning("Reranker API returned unexpected response, using fallback scoring")
            return self._fallback_scoring(query, documents)
            
        except requests.exceptions.RequestException as e:
            self.log_warning(f"Reranker API call failed: {str(e)}, using fallback scoring")
            return self._fallback_scoring(query, documents)
        except Exception as e:
            self.log_error(f"Score computation failed: {str(e)}", e)
            return [0.5] * len(documents)
    
    def _compute_scores_with_embeddings(self, query: str, documents: List[str]) -> List[float]:
        """
        Compute relevance scores using embeddings (for Ollama).
        
        Args:
            query: Query string
            documents: List of document texts
            
        Returns:
            List of relevance scores
        """
        try:
            import numpy as np
            
            # Get query embedding
            query_payload = {
                "model": self.model_name,
                "prompt": query
            }
            query_response = self.session.post(
                f"{self.api_url}/api/embeddings",
                json=query_payload,
                timeout=30
            )
            
            if query_response.status_code != 200:
                return self._fallback_scoring(query, documents)
            
            query_embedding = np.array(query_response.json().get('embedding', []))
            
            # Get document embeddings
            doc_embeddings = []
            for doc in documents:
                doc_payload = {
                    "model": self.model_name,
                    "prompt": doc
                }
                doc_response = self.session.post(
                    f"{self.api_url}/api/embeddings",
                    json=doc_payload,
                    timeout=30
                )
                
                if doc_response.status_code == 200:
                    doc_embedding = np.array(doc_response.json().get('embedding', []))
                    doc_embeddings.append(doc_embedding)
                else:
                    doc_embeddings.append(None)
            
            # Compute cosine similarity
            scores = []
            for doc_emb in doc_embeddings:
                if doc_emb is not None and len(query_embedding) == len(doc_emb):
                    # Cosine similarity
                    dot_product = np.dot(query_embedding, doc_emb)
                    norm_query = np.linalg.norm(query_embedding)
                    norm_doc = np.linalg.norm(doc_emb)
                    if norm_query > 0 and norm_doc > 0:
                        similarity = dot_product / (norm_query * norm_doc)
                        scores.append(float(similarity))
                    else:
                        scores.append(0.5)
                else:
                    scores.append(0.5)
            
            return scores
            
        except Exception as e:
            self.log_warning(f"Failed to compute scores with embeddings: {str(e)}, using fallback")
            return self._fallback_scoring(query, documents)
    
    def _fallback_scoring(self, query: str, documents: List[str]) -> List[float]:
        """
        Fallback scoring method using simple text matching.
        
        Args:
            query: Query string
            documents: List of document texts
            
        Returns:
            List of scores
        """
        query_lower = query.lower()
        query_words = set(query_lower.split())
        
        scores = []
        for doc in documents:
            doc_lower = doc.lower()
            doc_words = set(doc_lower.split())
            
            # Simple word overlap score
            if query_words:
                overlap = len(query_words & doc_words) / len(query_words)
            else:
                overlap = 0.0
            
            # Also check for exact phrase matches
            phrase_bonus = 0.0
            if query_lower in doc_lower:
                phrase_bonus = 0.3
            
            score = min(1.0, overlap + phrase_bonus)
            scores.append(score)
        
        return scores
    
    def compute_relevance_scores(
        self,
        query: str,
        documents: List[Document]
    ) -> List[float]:
        """
        Compute relevance scores for documents without reranking.
        
        Args:
            query: Query string
            documents: List of documents
            
        Returns:
            List of relevance scores
        """
        doc_texts = [doc.content for doc in documents]
        return self._compute_scores(query, doc_texts)
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the reranker model.
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.model_name,
            "api_url": self.api_url,
            "top_k": self.top_k
        }
    
    def close(self) -> None:
        """Close the session and clean up resources."""
        if hasattr(self, 'session'):
            self.session.close()
            self.log_info("BGERerankerHTTP session closed")

