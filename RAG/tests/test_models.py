"""
Unit tests for data models in the RAG system.
Tests serialization, deserialization, and validation functionality.
"""

import unittest
import json
import tempfile
import os
from datetime import datetime
from unittest.mock import patch

from langchain_rag.models.config import SystemConfig
from langchain_rag.models.document import Document
from langchain_rag.models.query import QueryConfig, QueryResponse


class TestSystemConfig(unittest.TestCase):
    """Test cases for SystemConfig model."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = SystemConfig()
        self.valid_config_data = {
            "embedding_model_name": "test-bge-m3",
            "embedding_api_url": "http://localhost:11434",
            "embedding_batch_size": 16,
            "llm_model_name": "test-qwen",
            "llm_api_url": "http://localhost:11434",
            "llm_max_tokens": 256,
            "llm_temperature": 0.5,
            "reranker_model_name": "test-reranker",
            "reranker_api_url": "http://localhost:11434",
            "reranker_top_k": 3,
            "chunk_size": 500,
            "chunk_overlap": 100,
            "faiss_index_type": "HNSW",
            "faiss_nlist": 50,
            "faiss_index_path": "./test_data/faiss_index",
            "log_level": "DEBUG",
            "max_concurrent_requests": 5,
            "cache_enabled": False
        }
    
    def test_default_config_validation(self):
        """Test that default configuration is valid."""
        self.assertTrue(self.config.validate())
    
    def test_config_to_dict(self):
        """Test configuration serialization to dictionary."""
        config_dict = self.config.to_dict()
        
        # Check that all expected keys are present
        expected_keys = [
            "embedding_model_name", "embedding_api_url", "embedding_batch_size",
            "llm_model_name", "llm_api_url", "llm_max_tokens", "llm_temperature",
            "reranker_model_name", "reranker_api_url", "reranker_top_k",
            "chunk_size", "chunk_overlap", "faiss_index_type", "faiss_nlist",
            "faiss_index_path", "log_level", "max_concurrent_requests", "cache_enabled"
        ]
        
        for key in expected_keys:
            self.assertIn(key, config_dict)
        
        # Check specific values
        self.assertEqual(config_dict["embedding_model_name"], "bge-m3")
        self.assertEqual(config_dict["llm_max_tokens"], 512)
        self.assertEqual(config_dict["cache_enabled"], True)
    
    def test_config_from_dict(self):
        """Test configuration deserialization from dictionary."""
        config = SystemConfig.from_dict(self.valid_config_data)
        
        self.assertEqual(config.embedding_model_name, "test-bge-m3")
        self.assertEqual(config.embedding_batch_size, 16)
        self.assertEqual(config.llm_temperature, 0.5)
        self.assertEqual(config.faiss_index_type, "HNSW")
        self.assertFalse(config.cache_enabled)
    
    def test_config_file_operations(self):
        """Test saving and loading configuration from file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            # Create config with custom values
            config = SystemConfig.from_dict(self.valid_config_data)
            
            # Save to file
            config.save_to_file(temp_path)
            self.assertTrue(os.path.exists(temp_path))
            
            # Load from file
            loaded_config = SystemConfig.load_from_file(temp_path)
            
            # Verify loaded config matches original
            self.assertEqual(loaded_config.embedding_model_name, config.embedding_model_name)
            self.assertEqual(loaded_config.llm_temperature, config.llm_temperature)
            self.assertEqual(loaded_config.cache_enabled, config.cache_enabled)
            
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_config_validation_invalid_values(self):
        """Test configuration validation with invalid values."""
        # Test negative batch size
        config = SystemConfig(embedding_batch_size=-1)
        self.assertFalse(config.validate())
        
        # Test invalid temperature
        config = SystemConfig(llm_temperature=3.0)
        self.assertFalse(config.validate())
        
        # Test invalid URL
        config = SystemConfig(embedding_api_url="invalid-url")
        self.assertFalse(config.validate())
        
        # Test invalid index type
        config = SystemConfig(faiss_index_type="INVALID")
        self.assertFalse(config.validate())
        
        # Test invalid log level
        config = SystemConfig(log_level="INVALID")
        self.assertFalse(config.validate())
    
    @patch.dict(os.environ, {
        'EMBEDDING_MODEL_NAME': 'env-bge-m3',
        'LLM_MAX_TOKENS': '1024',
        'CACHE_ENABLED': 'false'
    })
    def test_config_from_env(self):
        """Test loading configuration from environment variables."""
        config = SystemConfig.load_from_env()
        
        self.assertEqual(config.embedding_model_name, 'env-bge-m3')
        self.assertEqual(config.llm_max_tokens, 1024)
        self.assertFalse(config.cache_enabled)


class TestDocument(unittest.TestCase):
    """Test cases for Document model."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.document = Document(
            content="Test document content",
            metadata={"author": "test", "type": "text"},
            source="test.txt"
        )
    
    def test_document_creation(self):
        """Test document creation with default values."""
        doc = Document()
        
        # Check that ID is generated
        self.assertIsNotNone(doc.id)
        self.assertTrue(len(doc.id) > 0)
        
        # Check default values
        self.assertEqual(doc.content, "")
        self.assertEqual(doc.metadata, {})
        self.assertEqual(doc.source, "")
        self.assertIsInstance(doc.created_at, datetime)
        self.assertIsNone(doc.embedding)
    
    def test_document_to_dict(self):
        """Test document serialization to dictionary."""
        doc_dict = self.document.to_dict()
        
        expected_keys = ["id", "content", "metadata", "source", "created_at", "embedding"]
        for key in expected_keys:
            self.assertIn(key, doc_dict)
        
        self.assertEqual(doc_dict["content"], "Test document content")
        self.assertEqual(doc_dict["metadata"]["author"], "test")
        self.assertEqual(doc_dict["source"], "test.txt")
    
    def test_document_from_dict(self):
        """Test document deserialization from dictionary."""
        doc_dict = self.document.to_dict()
        reconstructed_doc = Document.from_dict(doc_dict)
        
        self.assertEqual(reconstructed_doc.id, self.document.id)
        self.assertEqual(reconstructed_doc.content, self.document.content)
        self.assertEqual(reconstructed_doc.metadata, self.document.metadata)
        self.assertEqual(reconstructed_doc.source, self.document.source)
        self.assertEqual(reconstructed_doc.created_at, self.document.created_at)
    
    def test_document_json_operations(self):
        """Test document JSON serialization and deserialization."""
        # Test to_json
        json_str = self.document.to_json()
        self.assertIsInstance(json_str, str)
        
        # Verify it's valid JSON
        parsed = json.loads(json_str)
        self.assertIn("content", parsed)
        
        # Test from_json
        reconstructed_doc = Document.from_json(json_str)
        self.assertEqual(reconstructed_doc.content, self.document.content)
        self.assertEqual(reconstructed_doc.metadata, self.document.metadata)
    
    def test_document_length(self):
        """Test document length calculation."""
        self.assertEqual(len(self.document), len("Test document content"))
        
        empty_doc = Document()
        self.assertEqual(len(empty_doc), 0)
    
    def test_document_string_representation(self):
        """Test document string representation."""
        doc_str = str(self.document)
        self.assertIn("Document", doc_str)
        self.assertIn("content_length=21", doc_str)
        self.assertIn("source=test.txt", doc_str)


class TestQueryConfig(unittest.TestCase):
    """Test cases for QueryConfig model."""
    
    def test_query_config_defaults(self):
        """Test QueryConfig default values."""
        config = QueryConfig()
        
        self.assertEqual(config.max_documents, 10)
        self.assertEqual(config.rerank_top_k, 5)
        self.assertEqual(config.max_tokens, 512)
        self.assertEqual(config.temperature, 0.7)
        self.assertTrue(config.include_sources)
    
    def test_query_config_serialization(self):
        """Test QueryConfig serialization and deserialization."""
        config = QueryConfig(
            max_documents=20,
            rerank_top_k=10,
            max_tokens=1024,
            temperature=0.5,
            include_sources=False
        )
        
        # Test to_dict
        config_dict = config.to_dict()
        expected_keys = ["max_documents", "rerank_top_k", "max_tokens", "temperature", "include_sources"]
        for key in expected_keys:
            self.assertIn(key, config_dict)
        
        # Test from_dict
        reconstructed_config = QueryConfig.from_dict(config_dict)
        self.assertEqual(reconstructed_config.max_documents, 20)
        self.assertEqual(reconstructed_config.rerank_top_k, 10)
        self.assertEqual(reconstructed_config.max_tokens, 1024)
        self.assertEqual(reconstructed_config.temperature, 0.5)
        self.assertFalse(reconstructed_config.include_sources)


class TestQueryResponse(unittest.TestCase):
    """Test cases for QueryResponse model."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.source_doc = Document(
            content="Source document",
            source="source.txt"
        )
        self.response = QueryResponse(
            query="Test query",
            answer="Test answer",
            sources=[self.source_doc],
            confidence_score=0.85,
            processing_time=1.5
        )
    
    def test_query_response_creation(self):
        """Test QueryResponse creation with default values."""
        response = QueryResponse(query="Test", answer="Answer")
        
        self.assertIsNotNone(response.query_id)
        self.assertEqual(response.query, "Test")
        self.assertEqual(response.answer, "Answer")
        self.assertEqual(response.sources, [])
        self.assertEqual(response.confidence_score, 0.0)
        self.assertEqual(response.processing_time, 0.0)
        self.assertIsInstance(response.timestamp, datetime)
    
    def test_query_response_serialization(self):
        """Test QueryResponse serialization and deserialization."""
        # Test to_dict
        response_dict = self.response.to_dict()
        
        expected_keys = ["query_id", "query", "answer", "sources", "confidence_score", "processing_time", "timestamp"]
        for key in expected_keys:
            self.assertIn(key, response_dict)
        
        self.assertEqual(response_dict["query"], "Test query")
        self.assertEqual(response_dict["answer"], "Test answer")
        self.assertEqual(response_dict["confidence_score"], 0.85)
        self.assertEqual(len(response_dict["sources"]), 1)
        
        # Test from_dict
        reconstructed_response = QueryResponse.from_dict(response_dict)
        self.assertEqual(reconstructed_response.query, self.response.query)
        self.assertEqual(reconstructed_response.answer, self.response.answer)
        self.assertEqual(reconstructed_response.confidence_score, self.response.confidence_score)
        self.assertEqual(len(reconstructed_response.sources), 1)
        self.assertEqual(reconstructed_response.sources[0].content, "Source document")
    
    def test_query_response_string_representation(self):
        """Test QueryResponse string representation."""
        response_str = str(self.response)
        self.assertIn("QueryResponse", response_str)
        self.assertIn("answer_length=11", response_str)
        self.assertIn("sources=1", response_str)


if __name__ == '__main__':
    unittest.main()