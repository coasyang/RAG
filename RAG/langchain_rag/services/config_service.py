"""
Configuration service for the RAG system.
"""

from typing import Any, Dict, Optional
import os
import threading

from ..models.config import SystemConfig
from ..utils.logger import LoggerMixin
from ..utils.exceptions import ConfigurationError


class ConfigService(LoggerMixin):
    """
    Service for managing system configuration.
    
    This service handles loading, validation, and runtime updates
    of system configuration parameters.
    """
    
    _instance: Optional['ConfigService'] = None
    _lock = threading.Lock()
    
    def __new__(cls) -> 'ConfigService':
        """Singleton pattern implementation."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        """Initialize the configuration service."""
        if hasattr(self, '_initialized'):
            return
            
        self._config: Optional[SystemConfig] = None
        self._config_file_path: Optional[str] = None
        self._observers = []
        self._initialized = True
        
        self.log_info("ConfigService initialized")
    
    def load_config(self, config_path: Optional[str] = None) -> SystemConfig:
        """
        Load configuration from file or environment variables.
        
        Args:
            config_path: Optional path to configuration file
            
        Returns:
            Loaded system configuration
            
        Raises:
            ConfigurationError: If configuration loading fails
        """
        try:
            if config_path and os.path.exists(config_path):
                self.log_info(f"Loading configuration from file: {config_path}")
                self._config = SystemConfig.load_from_file(config_path)
                self._config_file_path = config_path
            else:
                self.log_info("Loading configuration from environment variables")
                self._config = SystemConfig.load_from_env()
                
            # Validate configuration
            if not self._config.validate():
                raise ConfigurationError("Configuration validation failed")
                
            self.log_info("Configuration loaded successfully")
            self._notify_observers("config_loaded", self._config)
            
            return self._config
            
        except Exception as e:
            self.log_error(f"Failed to load configuration: {str(e)}", e)
            raise ConfigurationError(f"Configuration loading failed: {str(e)}")
    
    def get_config(self) -> SystemConfig:
        """
        Get current system configuration.
        
        Returns:
            Current system configuration
            
        Raises:
            ConfigurationError: If no configuration is loaded
        """
        if self._config is None:
            self.log_info("No configuration loaded, loading default configuration")
            # 默认加载配置文件，如果不存在则从环境变量加载
            default_config_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "config",
                "default_config.json"
            )
            if os.path.exists(default_config_path):
                self.load_config(default_config_path)
            else:
                self.load_config()
            
        return self._config
    
    def update_config(self, updates: Dict[str, Any]) -> bool:
        """
        Update configuration parameters at runtime.
        
        Args:
            updates: Dictionary of configuration updates
            
        Returns:
            True if update was successful
            
        Raises:
            ConfigurationError: If update fails or validation fails
        """
        try:
            if self._config is None:
                raise ConfigurationError("No configuration loaded")
            
            # Create a copy of current config
            current_dict = self._config.to_dict()
            current_dict.update(updates)
            
            # Create new config and validate
            new_config = SystemConfig.from_dict(current_dict)
            if not new_config.validate():
                raise ConfigurationError("Updated configuration failed validation")
            
            # Apply updates
            old_config = self._config
            self._config = new_config
            
            self.log_info(f"Configuration updated: {list(updates.keys())}")
            self._notify_observers("config_updated", self._config, old_config)
            
            # Save to file if we have a file path
            if self._config_file_path:
                self.save_config()
            
            return True
            
        except Exception as e:
            self.log_error(f"Failed to update configuration: {str(e)}", e)
            raise ConfigurationError(f"Configuration update failed: {str(e)}")
    
    def get_value(self, key: str, default: Any = None) -> Any:
        """
        Get a specific configuration value.
        
        Args:
            key: Configuration key
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        config = self.get_config()
        return getattr(config, key, default)
    
    def set_value(self, key: str, value: Any) -> bool:
        """
        Set a specific configuration value.
        
        Args:
            key: Configuration key
            value: New value
            
        Returns:
            True if successful
        """
        return self.update_config({key: value})
    
    def save_config(self, file_path: Optional[str] = None) -> None:
        """
        Save current configuration to file.
        
        Args:
            file_path: Optional file path, uses current path if not provided
            
        Raises:
            ConfigurationError: If save fails
        """
        try:
            if self._config is None:
                raise ConfigurationError("No configuration to save")
            
            save_path = file_path or self._config_file_path
            if not save_path:
                save_path = "./config/system_config.json"
            
            self._config.save_to_file(save_path)
            self._config_file_path = save_path
            
            self.log_info(f"Configuration saved to: {save_path}")
            
        except Exception as e:
            self.log_error(f"Failed to save configuration: {str(e)}", e)
            raise ConfigurationError(f"Configuration save failed: {str(e)}")
    
    def validate_config(self, config: Optional[SystemConfig] = None) -> bool:
        """
        Validate configuration parameters.
        
        Args:
            config: Optional config to validate, uses current if not provided
            
        Returns:
            True if configuration is valid
        """
        config_to_validate = config or self._config
        if config_to_validate is None:
            return False
        
        return config_to_validate.validate()
    
    def add_observer(self, observer_func) -> None:
        """
        Add an observer for configuration changes.
        
        Args:
            observer_func: Function to call when configuration changes
        """
        self._observers.append(observer_func)
        self.log_debug(f"Added configuration observer: {observer_func.__name__}")
    
    def remove_observer(self, observer_func) -> None:
        """
        Remove a configuration observer.
        
        Args:
            observer_func: Observer function to remove
        """
        if observer_func in self._observers:
            self._observers.remove(observer_func)
            self.log_debug(f"Removed configuration observer: {observer_func.__name__}")
    
    def _notify_observers(self, event_type: str, *args) -> None:
        """
        Notify all observers of configuration changes.
        
        Args:
            event_type: Type of event (config_loaded, config_updated)
            *args: Arguments to pass to observers
        """
        for observer in self._observers:
            try:
                observer(event_type, *args)
            except Exception as e:
                self.log_error(f"Observer {observer.__name__} failed: {str(e)}", e)
    
    def reset_to_defaults(self) -> SystemConfig:
        """
        Reset configuration to default values.
        
        Returns:
            Default system configuration
        """
        self._config = SystemConfig()
        self.log_info("Configuration reset to defaults")
        self._notify_observers("config_reset", self._config)
        return self._config