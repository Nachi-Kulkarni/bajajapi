"""Unified Configuration Management System

This module provides a centralized configuration management system that:
1. Consolidates all configuration sources
2. Supports environment-specific configurations
3. Eliminates hardcoded values
4. Provides type safety and validation
"""

import os
import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union
from dataclasses import dataclass, field
from pydantic import Field, field_validator, ConfigDict
from pydantic_settings import BaseSettings
from dotenv import load_dotenv
import logging

logger = logging.getLogger(__name__)


class UnifiedSettings(BaseSettings):
    """Unified configuration settings for the entire application"""
    
    # Environment
    environment: str = Field(default="development", alias="ENVIRONMENT")
    debug: bool = Field(default=True, alias="DEBUG")
    
    # API Configuration
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_prefix: str = Field(default="/hackrx", alias="API_PREFIX")
    api_key: str = Field(default="", alias="API_KEY")
    api_workers: int = Field(default=1, alias="API_WORKERS")
    api_timeout: int = Field(default=300, alias="API_TIMEOUT")
    
    # Security
    secret_key: str = Field(default="", alias="SECRET_KEY")
    allowed_hosts: list = Field(default=["*"], alias="ALLOWED_HOSTS")
    cors_origins: list = Field(default=["*"], alias="CORS_ORIGINS")
    
    # Database Configuration
    database_url: Optional[str] = Field(default=None, alias="DATABASE_URL")
    db_host: str = Field(default="localhost", alias="DB_HOST")
    db_port: int = Field(default=5432, alias="DB_PORT")
    db_name: str = Field(default="bajaj_hackathon", alias="DB_NAME")
    db_user: str = Field(default="postgres", alias="DB_USER")
    db_password: Optional[str] = Field(default=None, alias="DB_PASSWORD")
    db_pool_size: int = Field(default=10, alias="DB_POOL_SIZE")
    db_max_overflow: int = Field(default=20, alias="DB_MAX_OVERFLOW")
    db_pool_timeout: int = Field(default=30, alias="DB_POOL_TIMEOUT")
    
    # LLM Configuration
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1", alias="OPENROUTER_BASE_URL")
    openrouter_model: str = Field(default="deepseek/deepseek-chat-v3-0324:free", alias="OPENROUTER_MODEL")
    openrouter_timeout: int = Field(default=60, alias="OPENROUTER_TIMEOUT")
    openrouter_max_retries: int = Field(default=3, alias="OPENROUTER_MAX_RETRIES")
    
    # Embedding Configuration
    embedding_model: str = Field(default="dengcao/Qwen3-Embedding-0.6B:Q8_0", alias="EMBEDDING_MODEL")
    embedding_batch_size: int = Field(default=32, alias="EMBEDDING_BATCH_SIZE")
    embedding_max_length: int = Field(default=512, alias="EMBEDDING_MAX_LENGTH")
    embedding_device: str = Field(default="cpu", alias="EMBEDDING_DEVICE")
    embedding_max_retries: int = Field(default=3, alias="EMBEDDING_MAX_RETRIES")
    
    # Cross Encoder Configuration
    cross_encoder_model: str = Field(default="dengcao/Qwen3-Reranker-0.6B:Q8_0", alias="CROSS_ENCODER_MODEL")
    cross_encoder_batch_size: int = Field(default=16, alias="CROSS_ENCODER_BATCH_SIZE")
    cross_encoder_device: str = Field(default="cpu", alias="CROSS_ENCODER_DEVICE")
    
    # Ollama Configuration
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_timeout: int = Field(default=60, alias="OLLAMA_TIMEOUT")
    ollama_max_retries: int = Field(default=3, alias="OLLAMA_MAX_RETRIES")
    
    # Vector Store Configuration
    vector_store_type: str = Field(default="faiss", alias="VECTOR_STORE_TYPE")  # faiss, pinecone, chroma
    vector_store_path: str = Field(default="./storage/vector_db", alias="VECTOR_STORE_PATH")
    vector_dimension: int = Field(default=1024, alias="VECTOR_DIMENSION")
    vector_store_collection_name: str = Field(default="insurance_docs", alias="VECTOR_STORE_COLLECTION_NAME")
    vector_store_redis_prefix: str = Field(default="vector_db", alias="VECTOR_STORE_REDIS_PREFIX")
    vector_store_chroma_persist_directory: str = Field(default="./chroma_db", alias="VECTOR_STORE_CHROMA_PERSIST_DIRECTORY")
    vector_store_shard_count: int = Field(default=4, alias="VECTOR_STORE_SHARD_COUNT")
    vector_store_replication_factor: int = Field(default=2, alias="VECTOR_STORE_REPLICATION_FACTOR")
    vector_store_sharding_enabled: bool = Field(default=True, alias="VECTOR_STORE_SHARDING_ENABLED")
    
    # Vector Database Configuration (for distributed backend)
    vector_database: Dict[str, Any] = Field(default_factory=lambda: {
        "distributed": {
            "primary_backend": "faiss",
            "dimension": 1024,
            "collection_name": "insurance_docs",
            "redis": {
                "host": "localhost",
                "port": 6379,
                "prefix": "vector_db"
            },
            "chromadb": {
                "persist_directory": "./chroma_db"
            },
            "sharding": {
                "enabled": False,
                "shard_count": 2,
                "replication_factor": 1
            }
        }
    }, alias="VECTOR_DATABASE")
    
    # Pinecone Configuration (if used)
    pinecone_api_key: str = Field(default="", alias="PINECONE_API_KEY")
    pinecone_environment: str = Field(default="", alias="PINECONE_ENVIRONMENT")
    pinecone_index_name: str = Field(default="bajaj-insurance-rag", alias="PINECONE_INDEX_NAME")
    
    # Search Configuration
    max_search_results: int = Field(default=20, alias="MAX_SEARCH_RESULTS")
    rerank_top_k: int = Field(default=5, alias="RERANK_TOP_K")
    chunk_size: int = Field(default=512, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=50, alias="CHUNK_OVERLAP")
    similarity_threshold: float = Field(default=0.7, alias="SIMILARITY_THRESHOLD")
    
    # Document Processing
    max_document_size_mb: int = Field(default=50, alias="MAX_DOCUMENT_SIZE_MB")
    supported_formats: list = Field(default=["pdf", "txt", "md", "docx"], alias="SUPPORTED_FORMATS")
    temp_dir: str = Field(default="./temp_documents", alias="TEMP_DIR")
    cache_dir: str = Field(default="./cache", alias="CACHE_DIR")
    embedding_cache_dir: str = Field(default="./cache/embeddings", alias="EMBEDDING_CACHE_DIR")
    
    # Query Understanding Configuration
    qu_enable_multilingual: bool = Field(default=True, alias="QU_ENABLE_MULTILINGUAL")
    qu_enable_intent_classification: bool = Field(default=True, alias="QU_ENABLE_INTENT")
    qu_enable_entity_extraction: bool = Field(default=True, alias="QU_ENABLE_ENTITIES")
    qu_enable_query_expansion: bool = Field(default=True, alias="QU_ENABLE_EXPANSION")
    qu_min_confidence: float = Field(default=0.3, alias="QU_MIN_CONFIDENCE")
    qu_language_threshold: float = Field(default=0.6, alias="QU_LANG_THRESHOLD")
    qu_intent_threshold: float = Field(default=0.4, alias="QU_INTENT_THRESHOLD")
    qu_entity_threshold: float = Field(default=0.5, alias="QU_ENTITY_THRESHOLD")
    qu_batch_size: int = Field(default=32, alias="QU_BATCH_SIZE")
    qu_max_query_length: int = Field(default=1000, alias="QU_MAX_QUERY_LENGTH")
    qu_timeout: int = Field(default=30, alias="QU_TIMEOUT")
    
    # Translation Services
    google_translate_api_key: str = Field(default="", alias="GOOGLE_TRANSLATE_API_KEY")
    azure_translator_key: str = Field(default="", alias="AZURE_TRANSLATOR_KEY")
    azure_translator_region: str = Field(default="", alias="AZURE_TRANSLATOR_REGION")
    
    # Caching Configuration
    enable_caching: bool = Field(default=True, alias="ENABLE_CACHING")
    cache_ttl_seconds: int = Field(default=3600, alias="CACHE_TTL_SECONDS")
    cache_max_size: int = Field(default=1000, alias="CACHE_MAX_SIZE")
    redis_url: Optional[str] = Field(default=None, alias="REDIS_URL")
    redis_host: str = Field(default="localhost", alias="REDIS_HOST")
    redis_port: int = Field(default=6379, alias="REDIS_PORT")
    redis_password: Optional[str] = Field(default=None, alias="REDIS_PASSWORD")
    redis_db: int = Field(default=0, alias="REDIS_DB")
    
    # Redis Configuration (nested object)
    redis: Dict[str, Any] = Field(default_factory=lambda: {
        "host": "localhost",
        "port": 6379,
        "password": None,
        "db": 0
    }, alias="REDIS")
    
    # Logging Configuration
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_file: str = Field(default="app.log", alias="LOG_FILE")
    log_format: str = Field(default="%(asctime)s - %(name)s - %(levelname)s - %(message)s", alias="LOG_FORMAT")
    log_max_size: int = Field(default=10485760, alias="LOG_MAX_SIZE")  # 10MB
    log_backup_count: int = Field(default=5, alias="LOG_BACKUP_COUNT")
    log_queries: bool = Field(default=True, alias="LOG_QUERIES")
    log_results: bool = Field(default=False, alias="LOG_RESULTS")
    
    # Performance Configuration
    async_processing: bool = Field(default=True, alias="ASYNC_PROCESSING")
    max_concurrent_requests: int = Field(default=10, alias="MAX_CONCURRENT_REQUESTS")
    request_timeout: int = Field(default=300, alias="REQUEST_TIMEOUT")
    connection_pool_size: int = Field(default=20, alias="CONNECTION_POOL_SIZE")
    
    # Monitoring and Health
    health_check_interval: int = Field(default=30, alias="HEALTH_CHECK_INTERVAL")
    metrics_enabled: bool = Field(default=True, alias="METRICS_ENABLED")
    
    @field_validator('environment')
    @classmethod
    def validate_environment(cls, v):
        allowed = ['development', 'testing', 'staging', 'production']
        if v not in allowed:
            raise ValueError(f'Environment must be one of {allowed}')
        return v
    
    @field_validator('log_level')
    @classmethod
    def validate_log_level(cls, v):
        allowed = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
        if v.upper() not in allowed:
            raise ValueError(f'Log level must be one of {allowed}')
        return v.upper()
    
    @field_validator('vector_store_type')
    @classmethod
    def validate_vector_store_type(cls, v):
        allowed = ['faiss', 'pinecone', 'chroma']
        if v not in allowed:
            raise ValueError(f'Vector store type must be one of {allowed}')
        return v
    
    model_config = ConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="forbid"
    )


class ConfigManager:
    """Centralized configuration manager"""
    
    _instance = None
    _settings = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._settings is None:
            self._load_configuration()
    
    def _load_configuration(self):
        """Load configuration from multiple sources"""
        # Load environment variables
        load_dotenv()
        
        # Load base configuration
        self._settings = UnifiedSettings()
        
        # Load environment-specific overrides
        self._load_environment_overrides()
        
        # Load configuration files if they exist
        self._load_config_files()
        
        logger.info(f"Configuration loaded for environment: {self._settings.environment}")
    
    def _load_environment_overrides(self):
        """Load environment-specific configuration overrides"""
        env = self._settings.environment
        
        # Environment-specific defaults
        env_defaults = {
            'development': {
                'debug': True,
                'log_level': 'DEBUG',
                'log_queries': True,
                'log_results': True,
                'qu_min_confidence': 0.2,
                'async_processing': False,  # Simpler for development
            },
            'testing': {
                'debug': False,
                'log_level': 'WARNING',
                'log_queries': False,
                'log_results': False,
                'cache_ttl_seconds': 60,  # Short cache for testing
                'async_processing': False,
            },
            'staging': {
                'debug': False,
                'log_level': 'INFO',
                'log_queries': True,
                'log_results': False,
                'qu_min_confidence': 0.4,
                'async_processing': True,
            },
            'production': {
                'debug': False,
                'log_level': 'WARNING',
                'log_queries': False,
                'log_results': False,
                'qu_min_confidence': 0.5,
                'qu_timeout': 15,  # Shorter timeout for production
                'async_processing': True,
                'allowed_hosts': [],  # Should be configured properly
                'cors_origins': [],  # Should be configured properly
            }
        }
        
        if env in env_defaults:
            for key, value in env_defaults[env].items():
                if hasattr(self._settings, key):
                    # Only override if not explicitly set in environment
                    env_var = key.upper()
                    if env_var not in os.environ:
                        setattr(self._settings, key, value)
    
    def _load_config_files(self):
        """Load configuration from JSON/YAML files if they exist"""
        config_dir = Path("config")
        if not config_dir.exists():
            return
        
        # Load base config
        base_config_file = config_dir / "base.yaml"
        if base_config_file.exists():
            self._load_yaml_config(base_config_file)
        
        # Load environment-specific config
        env_config_file = config_dir / f"{self._settings.environment}.yaml"
        if env_config_file.exists():
            self._load_yaml_config(env_config_file)
    
    def _load_yaml_config(self, config_file: Path):
        """Load configuration from YAML file with nested structure support"""
        try:
            with open(config_file, 'r') as f:
                config_data = yaml.safe_load(f)
            
            self._apply_yaml_config(config_data)
                    
        except Exception as e:
            logger.warning(f"Failed to load config file {config_file}: {e}")
    
    def _apply_yaml_config(self, config_data: Dict[str, Any], prefix: str = ""):
        """Recursively apply YAML configuration to settings"""
        for key, value in config_data.items():
            if isinstance(value, dict):
                # Handle nested configuration
                self._apply_yaml_config(value, f"{prefix}{key}_" if prefix else f"{key}_")
            else:
                # Map to UnifiedSettings field names
                setting_key = self._map_to_settings_key(prefix + key)
                if hasattr(self._settings, setting_key):
                    setattr(self._settings, setting_key, value)
    
    def _map_to_settings_key(self, yaml_key: str) -> str:
        """Map YAML key to UnifiedSettings field name"""
        # Handle common mappings
        mappings = {
            'api_host': 'api_host',
            'api_port': 'api_port',
            'api_prefix': 'api_prefix',
            'api_debug': 'debug',
            'api_workers': 'api_workers',
            'api_timeout': 'api_timeout',
            'api_reload': 'reload',
            'security_secret_key': 'secret_key',
            'security_api_key': 'api_key',
            'security_allowed_hosts': 'allowed_hosts',
            'security_cors_origins': 'cors_origins',
            'database_url': 'database_url',
            'database_host': 'db_host',
            'database_port': 'db_port',
            'database_name': 'db_name',
            'database_user': 'db_user',
            'database_password': 'db_password',
            'database_pool_size': 'db_pool_size',
            'database_max_overflow': 'db_max_overflow',
            'database_pool_timeout': 'db_pool_timeout',
            'database_echo': 'echo',
            'llm_openrouter_api_key': 'openrouter_api_key',
            'llm_openrouter_base_url': 'openrouter_base_url',
            'llm_openrouter_model': 'openrouter_model',
            'llm_openrouter_timeout': 'openrouter_timeout',
            'llm_openrouter_max_retries': 'openrouter_max_retries',
            'llm_ollama_base_url': 'ollama_base_url',
            'llm_ollama_timeout': 'ollama_timeout',
            'llm_ollama_max_retries': 'ollama_max_retries',
            'embedding_model': 'embedding_model',
            'embedding_batch_size': 'embedding_batch_size',
            'embedding_max_length': 'embedding_max_length',
            'embedding_device': 'embedding_device',
            'cross_encoder_model': 'cross_encoder_model',
            'cross_encoder_batch_size': 'cross_encoder_batch_size',
            'cross_encoder_device': 'cross_encoder_device',
            'vector_store_type': 'vector_store_type',
            'vector_store_path': 'vector_store_path',
            'vector_store_dimension': 'vector_dimension',
            'pinecone_api_key': 'pinecone_api_key',
            'pinecone_environment': 'pinecone_environment',
            'pinecone_index_name': 'pinecone_index_name',
            'search_max_results': 'max_search_results',
            'search_rerank_top_k': 'rerank_top_k',
            'search_similarity_threshold': 'similarity_threshold',
            'search_chunk_size': 'chunk_size',
            'search_chunk_overlap': 'chunk_overlap',
            'document_processing_max_size_mb': 'max_document_size_mb',
            'document_processing_supported_formats': 'supported_formats',
            'document_processing_temp_dir': 'temp_dir',
            'document_processing_cache_dir': 'cache_dir',
            'query_understanding_multilingual_enabled': 'qu_enable_multilingual',
            'query_understanding_intent_classification_enabled': 'qu_enable_intent_classification',
            'query_understanding_entity_extraction_enabled': 'qu_enable_entity_extraction',
            'query_understanding_query_expansion_enabled': 'qu_enable_query_expansion',
            'query_understanding_multilingual_google_api_key': 'google_translate_api_key',
            'query_understanding_multilingual_azure_key': 'azure_translator_key',
            'query_understanding_multilingual_azure_region': 'azure_translator_region',
            'query_understanding_thresholds_min_confidence': 'qu_min_confidence',
            'query_understanding_thresholds_language_detection': 'qu_language_threshold',
            'query_understanding_thresholds_intent_classification': 'qu_intent_threshold',
            'query_understanding_thresholds_entity_extraction': 'qu_entity_threshold',
            'query_understanding_performance_batch_size': 'qu_batch_size',
            'query_understanding_performance_timeout': 'qu_timeout',
            'caching_enabled': 'enable_caching',
            'caching_ttl_seconds': 'cache_ttl_seconds',
            'caching_max_size': 'cache_max_size',
            'caching_redis_url': 'redis_url',
            'caching_redis_host': 'redis_host',
            'caching_redis_port': 'redis_port',
            'caching_redis_password': 'redis_password',
            'caching_redis_db': 'redis_db',
            'logging_level': 'log_level',
            'logging_file': 'log_file',
            'logging_format': 'log_format',
            'logging_max_size': 'log_max_size',
            'logging_backup_count': 'log_backup_count',
            'logging_log_queries': 'log_queries',
            'logging_log_results': 'log_results',
            'performance_async_processing': 'async_processing',
            'performance_max_concurrent_requests': 'max_concurrent_requests',
            'performance_request_timeout': 'request_timeout',
            'performance_connection_pool_size': 'connection_pool_size',
            'monitoring_metrics_enabled': 'metrics_enabled',
            'monitoring_health_check_interval': 'health_check_interval',
            'circuit_breaker_failure_threshold': 'failure_threshold',
            'circuit_breaker_recovery_timeout': 'recovery_timeout',
        }
        
        # Check direct mapping
        if yaml_key in mappings:
            return mappings[yaml_key]
        
        # Convert camelCase/snake_case to UnifiedSettings format
        return yaml_key.lower().replace('-', '_')
    
    @property
    def settings(self) -> UnifiedSettings:
        """Get the current settings"""
        return self._settings
    
    def get(self, key: str, default=None):
        """Get a configuration value"""
        return getattr(self._settings, key, default)
    
    def get_database_url(self) -> str:
        """Get the complete database URL"""
        if self._settings.database_url:
            return self._settings.database_url
        
        password_part = f":{self._settings.db_password}" if self._settings.db_password else ""
        return f"postgresql://{self._settings.db_user}{password_part}@{self._settings.db_host}:{self._settings.db_port}/{self._settings.db_name}"
    
    def get_query_understanding_config(self) -> Dict[str, Any]:
        """Get query understanding configuration as a dictionary"""
        return {
            'pipeline': {
                'enable_multilingual': self._settings.qu_enable_multilingual,
                'enable_intent_classification': self._settings.qu_enable_intent_classification,
                'enable_entity_extraction': self._settings.qu_enable_entity_extraction,
                'enable_query_expansion': self._settings.qu_enable_query_expansion
            },
            'thresholds': {
                'min_confidence_threshold': self._settings.qu_min_confidence,
                'language_detection_threshold': self._settings.qu_language_threshold,
                'intent_classification_threshold': self._settings.qu_intent_threshold,
                'entity_extraction_threshold': self._settings.qu_entity_threshold
            },
            'performance': {
                'batch_size': self._settings.qu_batch_size,
                'max_query_length': self._settings.qu_max_query_length,
                'timeout_seconds': self._settings.qu_timeout
            },
            'cache': {
                'enable_caching': self._settings.enable_caching,
                'cache_ttl_seconds': self._settings.cache_ttl_seconds,
                'cache_max_size': self._settings.cache_max_size
            },
            'logging': {
                'log_level': self._settings.log_level,
                'log_queries': self._settings.log_queries,
                'log_results': self._settings.log_results
            },
            'multilingual': {
                'google_api_key': self._settings.google_translate_api_key,
                'azure_key': self._settings.azure_translator_key,
                'azure_region': self._settings.azure_translator_region
            }
        }
    
    def is_production(self) -> bool:
        """Check if running in production environment"""
        return self._settings.environment == 'production'
    
    def is_development(self) -> bool:
        """Check if running in development environment"""
        return self._settings.environment == 'development'
    
    def reload(self):
        """Reload configuration"""
        self._settings = None
        self._load_configuration()


# Global configuration manager instance
config_manager = ConfigManager()

# Convenience function to get settings
def get_settings() -> UnifiedSettings:
    """Get the global settings instance"""
    return config_manager.settings

# Convenience function to get config manager
def get_config_manager() -> ConfigManager:
    """Get the global config manager instance"""
    return config_manager