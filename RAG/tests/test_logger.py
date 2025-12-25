"""
Unit tests for logging utilities.
Tests logger setup, configuration, and mixin functionality.
"""

import unittest
import logging
import tempfile
import os
from io import StringIO
from unittest.mock import patch

from langchain_rag.utils.logger import setup_logger, get_logger, LoggerMixin


class TestLoggerSetup(unittest.TestCase):
    """Test cases for logger setup functions."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Clear any existing loggers
        logging.getLogger("test_logger").handlers.clear()
        logging.getLogger("langchain_rag").handlers.clear()
    
    def test_setup_logger_default(self):
        """Test setting up logger with default parameters."""
        logger = setup_logger("test_logger")
        
        self.assertIsInstance(logger, logging.Logger)
        self.assertEqual(logger.name, "test_logger")
        self.assertEqual(logger.level, logging.INFO)
        self.assertTrue(len(logger.handlers) > 0)
    
    def test_setup_logger_custom_level(self):
        """Test setting up logger with custom log level."""
        logger = setup_logger("test_logger", level="DEBUG")
        
        self.assertEqual(logger.level, logging.DEBUG)
        
        # Test with invalid level (should default to INFO)
        logger = setup_logger("test_logger2", level="INVALID")
        self.assertEqual(logger.level, logging.INFO)
    
    def test_setup_logger_with_file(self):
        """Test setting up logger with file output."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.log', delete=False) as f:
            temp_path = f.name
        
        try:
            logger = setup_logger("test_logger", log_file=temp_path)
            
            # Should have both console and file handlers
            self.assertEqual(len(logger.handlers), 2)
            
            # Test logging to file
            logger.info("Test message")
            
            # Close file handlers to release file lock on Windows
            for handler in logger.handlers[:]:
                if isinstance(handler, logging.FileHandler):
                    handler.close()
                    logger.removeHandler(handler)
            
            # Check that file was written to
            with open(temp_path, 'r') as f:
                content = f.read()
                self.assertIn("Test message", content)
                
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_setup_logger_custom_format(self):
        """Test setting up logger with custom format."""
        custom_format = "%(levelname)s - %(message)s"
        logger = setup_logger("test_logger", format_string=custom_format)
        
        # Verify format was applied to handlers
        for handler in logger.handlers:
            self.assertEqual(handler.formatter._fmt, custom_format)
    
    def test_get_logger_existing(self):
        """Test getting an existing logger."""
        # First create a logger
        original_logger = setup_logger("test_logger")
        
        # Get the same logger
        retrieved_logger = get_logger("test_logger")
        
        self.assertIs(original_logger, retrieved_logger)
    
    def test_get_logger_new(self):
        """Test getting a new logger that doesn't exist."""
        logger = get_logger("new_test_logger")
        
        self.assertIsInstance(logger, logging.Logger)
        self.assertEqual(logger.name, "new_test_logger")
        self.assertTrue(len(logger.handlers) > 0)
    
    def test_get_logger_default_name(self):
        """Test getting logger with default name."""
        logger = get_logger()
        
        self.assertEqual(logger.name, "langchain_rag")


class TestLoggerMixin(unittest.TestCase):
    """Test cases for LoggerMixin class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a test class that uses LoggerMixin
        class TestClass(LoggerMixin):
            def __init__(self):
                pass
        
        self.test_instance = TestClass()
    
    def test_logger_property(self):
        """Test that logger property returns a logger instance."""
        logger = self.test_instance.logger
        
        self.assertIsInstance(logger, logging.Logger)
        self.assertIn("TestClass", logger.name)
    
    def test_logger_property_caching(self):
        """Test that logger property caches the logger instance."""
        logger1 = self.test_instance.logger
        logger2 = self.test_instance.logger
        
        self.assertIs(logger1, logger2)
    
    @patch('sys.stdout', new_callable=StringIO)
    def test_log_info(self, mock_stdout):
        """Test log_info method."""
        # Set up logger to output to stdout for testing
        logger = setup_logger("test_mixin_logger", level="INFO")
        self.test_instance._logger = logger
        
        self.test_instance.log_info("Test info message")
        
        # Note: In real testing, we'd need to capture the actual log output
        # This is a simplified test to verify the method doesn't raise exceptions
        # and calls the underlying logger
    
    @patch('sys.stdout', new_callable=StringIO)
    def test_log_info_with_context(self, mock_stdout):
        """Test log_info method with context kwargs."""
        logger = setup_logger("test_mixin_logger", level="INFO")
        self.test_instance._logger = logger
        
        self.test_instance.log_info("Test message", user_id="123", action="test")
        
        # Verify method executes without error
    
    @patch('sys.stdout', new_callable=StringIO)
    def test_log_warning(self, mock_stdout):
        """Test log_warning method."""
        logger = setup_logger("test_mixin_logger", level="WARNING")
        self.test_instance._logger = logger
        
        self.test_instance.log_warning("Test warning message")
    
    @patch('sys.stdout', new_callable=StringIO)
    def test_log_error(self, mock_stdout):
        """Test log_error method."""
        logger = setup_logger("test_mixin_logger", level="ERROR")
        self.test_instance._logger = logger
        
        # Test without exception
        self.test_instance.log_error("Test error message")
        
        # Test with exception
        try:
            raise ValueError("Test exception")
        except ValueError as e:
            self.test_instance.log_error("Error occurred", exception=e)
    
    @patch('sys.stdout', new_callable=StringIO)
    def test_log_debug(self, mock_stdout):
        """Test log_debug method."""
        logger = setup_logger("test_mixin_logger", level="DEBUG")
        self.test_instance._logger = logger
        
        self.test_instance.log_debug("Test debug message")
    
    def test_log_methods_with_kwargs(self):
        """Test that all log methods handle kwargs properly."""
        logger = setup_logger("test_mixin_logger", level="DEBUG")
        self.test_instance._logger = logger
        
        context = {"user": "test_user", "session": "abc123"}
        
        # All these should execute without error
        self.test_instance.log_info("Info message", **context)
        self.test_instance.log_warning("Warning message", **context)
        self.test_instance.log_error("Error message", **context)
        self.test_instance.log_debug("Debug message", **context)


class TestLoggerIntegration(unittest.TestCase):
    """Integration tests for logger functionality."""
    
    def test_logger_output_levels(self):
        """Test that different log levels work correctly."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.log', delete=False) as f:
            temp_path = f.name
        
        try:
            # Create logger with DEBUG level
            logger = setup_logger("integration_test", level="DEBUG", log_file=temp_path)
            
            # Log messages at different levels
            logger.debug("Debug message")
            logger.info("Info message")
            logger.warning("Warning message")
            logger.error("Error message")
            
            # Close file handlers to release file lock on Windows
            for handler in logger.handlers[:]:
                if isinstance(handler, logging.FileHandler):
                    handler.close()
                    logger.removeHandler(handler)
            
            # Read log file and verify messages
            with open(temp_path, 'r') as f:
                content = f.read()
            
            self.assertIn("Debug message", content)
            self.assertIn("Info message", content)
            self.assertIn("Warning message", content)
            self.assertIn("Error message", content)
            
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_logger_filtering(self):
        """Test that log level filtering works correctly."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.log', delete=False) as f:
            temp_path = f.name
        
        try:
            # Create logger with WARNING level
            logger = setup_logger("filter_test", level="WARNING", log_file=temp_path)
            
            # Log messages at different levels
            logger.debug("Debug message")  # Should not appear
            logger.info("Info message")    # Should not appear
            logger.warning("Warning message")  # Should appear
            logger.error("Error message")      # Should appear
            
            # Close file handlers to release file lock on Windows
            for handler in logger.handlers[:]:
                if isinstance(handler, logging.FileHandler):
                    handler.close()
                    logger.removeHandler(handler)
            
            # Read log file and verify filtering
            with open(temp_path, 'r') as f:
                content = f.read()
            
            self.assertNotIn("Debug message", content)
            self.assertNotIn("Info message", content)
            self.assertIn("Warning message", content)
            self.assertIn("Error message", content)
            
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)


if __name__ == '__main__':
    unittest.main()