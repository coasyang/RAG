"""
Unit tests for configuration service.
Tests configuration loading, validation, and runtime updates.
"""

import unittest
import tempfile
import os
import json
from unittest.mock import patch, MagicMock

from langchain_rag.services.config_service import ConfigService
from langchain_rag.models.config import SystemConfig
from langchain_rag.utils.exceptions import ConfigurationError


class TestConfigService(unittest.TestCase):
    """Test cases for ConfigService."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Reset singleton instance for each test
        ConfigService._instance = None
        self.config_service = ConfigService()
        
        # Create test config data
        self.test_config_data = {
            "embedding_model_name": "test-bge-m3",
            "llm_max_tokens": 256,
            "chunk_size": 500,
            "log_level": "DEBUG"
        }
    
    def tearDown(self):
        """Clean up after tests."""
        # Reset singleton instance
        ConfigService._instance = None
    
    def test_singleton_pattern(self):
        """Test that ConfigService implements singleton pattern."""
        service1 = ConfigService()
        service2 = ConfigService()
        
        self.assertIs(service1, service2)
    
    def test_load_config_from_file(self):
        """Test loading configuration from file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(self.test_config_data, f)
            temp_path = f.name
        
        try:
            config = self.config_service.load_config(temp_path)
            
            self.assertIsInstance(config, SystemConfig)
            self.assertEqual(config.embedding_model_name, "test-bge-m3")
            self.assertEqual(config.llm_max_tokens, 256)
            self.assertEqual(config.chunk_size, 500)
            self.assertEqual(config.log_level, "DEBUG")
            
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_load_config_from_env(self):
        """Test loading configuration from environment variables."""
        with patch.dict(os.environ, {
            'EMBEDDING_MODEL_NAME': 'env-test-model',
            'LLM_MAX_TOKENS': '1024'
        }):
            config = self.config_service.load_config()
            
            self.assertEqual(config.embedding_model_name, 'env-test-model')
            self.assertEqual(config.llm_max_tokens, 1024)
    
    def test_load_config_nonexistent_file(self):
        """Test loading configuration when file doesn't exist falls back to env."""
        config = self.config_service.load_config("/nonexistent/path.json")
        
        # Should load from environment/defaults
        self.assertIsInstance(config, SystemConfig)
    
    def test_load_config_invalid_file(self):
        """Test loading configuration from invalid file raises error."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write("invalid json content")
            temp_path = f.name
        
        try:
            with self.assertRaises(ConfigurationError):
                self.config_service.load_config(temp_path)
                
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_get_config_loads_default_if_none(self):
        """Test that get_config loads default configuration if none exists."""
        config = self.config_service.get_config()
        
        self.assertIsInstance(config, SystemConfig)
        self.assertTrue(config.validate())
    
    def test_update_config_success(self):
        """Test successful configuration update."""
        # Load initial config
        self.config_service.load_config()
        
        # Update configuration
        updates = {
            "llm_max_tokens": 1024,
            "llm_temperature": 0.5,
            "chunk_size": 2000
        }
        
        result = self.config_service.update_config(updates)
        self.assertTrue(result)
        
        # Verify updates were applied
        config = self.config_service.get_config()
        self.assertEqual(config.llm_max_tokens, 1024)
        self.assertEqual(config.llm_temperature, 0.5)
        self.assertEqual(config.chunk_size, 2000)
    
    def test_update_config_invalid_values(self):
        """Test configuration update with invalid values raises error."""
        self.config_service.load_config()
        
        # Try to update with invalid values
        invalid_updates = {
            "llm_max_tokens": -1,  # Invalid negative value
            "faiss_index_type": "INVALID"  # Invalid index type
        }
        
        with self.assertRaises(ConfigurationError):
            self.config_service.update_config(invalid_updates)
    
    def test_update_config_no_config_loaded(self):
        """Test updating configuration when none is loaded raises error."""
        with self.assertRaises(ConfigurationError):
            self.config_service.update_config({"llm_max_tokens": 1024})
    
    def test_get_value(self):
        """Test getting specific configuration values."""
        self.config_service.load_config()
        
        # Test existing value
        value = self.config_service.get_value("llm_max_tokens")
        self.assertEqual(value, 512)  # Default value
        
        # Test non-existent value with default
        value = self.config_service.get_value("nonexistent_key", "default_value")
        self.assertEqual(value, "default_value")
    
    def test_set_value(self):
        """Test setting specific configuration values."""
        self.config_service.load_config()
        
        result = self.config_service.set_value("llm_max_tokens", 2048)
        self.assertTrue(result)
        
        # Verify value was set
        value = self.config_service.get_value("llm_max_tokens")
        self.assertEqual(value, 2048)
    
    def test_save_config(self):
        """Test saving configuration to file."""
        self.config_service.load_config()
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            self.config_service.save_config(temp_path)
            
            # Verify file was created and contains valid config
            self.assertTrue(os.path.exists(temp_path))
            
            with open(temp_path, 'r') as f:
                saved_data = json.load(f)
            
            self.assertIn("embedding_model_name", saved_data)
            self.assertIn("llm_max_tokens", saved_data)
            
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_save_config_no_config_loaded(self):
        """Test saving configuration when none is loaded raises error."""
        with self.assertRaises(ConfigurationError):
            self.config_service.save_config("/tmp/test_config.json")
    
    def test_validate_config(self):
        """Test configuration validation."""
        self.config_service.load_config()
        
        # Test validating current config
        result = self.config_service.validate_config()
        self.assertTrue(result)
        
        # Test validating custom config
        valid_config = SystemConfig()
        result = self.config_service.validate_config(valid_config)
        self.assertTrue(result)
        
        # Test validating invalid config
        invalid_config = SystemConfig(llm_max_tokens=-1)
        result = self.config_service.validate_config(invalid_config)
        self.assertFalse(result)
    
    def test_validate_config_no_config(self):
        """Test validation when no config is loaded."""
        result = self.config_service.validate_config()
        self.assertFalse(result)
    
    def test_observer_pattern(self):
        """Test configuration change observer pattern."""
        observer_calls = []
        
        def test_observer(event_type, *args):
            observer_calls.append((event_type, args))
        
        # Add observer
        self.config_service.add_observer(test_observer)
        
        # Load config should trigger observer
        self.config_service.load_config()
        self.assertEqual(len(observer_calls), 1)
        self.assertEqual(observer_calls[0][0], "config_loaded")
        
        # Update config should trigger observer
        self.config_service.update_config({"llm_max_tokens": 1024})
        self.assertEqual(len(observer_calls), 2)
        self.assertEqual(observer_calls[1][0], "config_updated")
        
        # Remove observer
        self.config_service.remove_observer(test_observer)
        
        # Further updates should not trigger observer
        self.config_service.update_config({"chunk_size": 2000})
        self.assertEqual(len(observer_calls), 2)  # No new calls
    
    def test_observer_exception_handling(self):
        """Test that observer exceptions don't break the service."""
        def failing_observer(event_type, *args):
            raise Exception("Observer failed")
        
        self.config_service.add_observer(failing_observer)
        
        # This should not raise an exception despite the failing observer
        self.config_service.load_config()
        
        # Service should still work normally
        config = self.config_service.get_config()
        self.assertIsInstance(config, SystemConfig)
    
    def test_reset_to_defaults(self):
        """Test resetting configuration to defaults."""
        # Load and modify config
        self.config_service.load_config()
        self.config_service.update_config({"llm_max_tokens": 2048})
        
        # Reset to defaults
        default_config = self.config_service.reset_to_defaults()
        
        self.assertIsInstance(default_config, SystemConfig)
        self.assertEqual(default_config.llm_max_tokens, 512)  # Default value
        
        # Verify current config is also reset
        current_config = self.config_service.get_config()
        self.assertEqual(current_config.llm_max_tokens, 512)


if __name__ == '__main__':
    unittest.main()