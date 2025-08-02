"""Configuration for Query Understanding Module

This module now uses the unified configuration system but maintains
backward compatibility with the existing QueryUnderstandingConfig class.
"""

from typing import Dict, Any, List
from dataclasses import dataclass
import os
from pathlib import Path

try:
    from src.core.config_manager import get_config_manager
    _unified_config_available = True
except ImportError:
    _unified_config_available = False

@dataclass
class QueryUnderstandingConfig:
    """Configuration class for Query Understanding Pipeline
    
    This class now acts as a wrapper around the unified configuration system
    while maintaining backward compatibility.
    """
    
    def __init__(self):
        if _unified_config_available:
            self._config_manager = get_config_manager()
            self._load_from_unified_config()
        else:
            self._load_defaults()
    
    def _load_from_unified_config(self):
        """Load configuration from unified config manager"""
        settings = self._config_manager.settings
        
        # Pipeline settings
        self.enable_multilingual = settings.qu_enable_multilingual
        self.enable_intent_classification = settings.qu_enable_intent_classification
        self.enable_entity_extraction = settings.qu_enable_entity_extraction
        self.enable_query_expansion = settings.qu_enable_query_expansion
        
        # Confidence thresholds
        self.min_confidence_threshold = settings.qu_min_confidence
        self.language_detection_threshold = settings.qu_language_threshold
        self.intent_classification_threshold = settings.qu_intent_threshold
        self.entity_extraction_threshold = settings.qu_entity_threshold
        
        # Intent Classification settings
        self.intent_use_ml_model = False  # Set to True when ML model is available
        self.intent_ml_model_path = ""
        self.intent_keyword_weight = 0.6
        self.intent_pattern_weight = 0.4
        
        # Entity Extraction settings
        self.entity_overlap_strategy = "highest_confidence"  # "highest_confidence", "longest_match", "merge"
        self.entity_normalization_enabled = True
        self.entity_custom_patterns_path = ""
        
        # Query Expansion settings
        self.expansion_max_synonyms = 5
        self.expansion_max_related_terms = 3
        self.expansion_max_reformulations = 3
        self.expansion_use_embeddings = False  # Set to True when embedding model is available
        self.expansion_embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
        self.expansion_similarity_threshold = 0.7
        
        # Multilingual settings
        self.multilingual_default_language = "english"
        self.multilingual_translation_service = "internal"  # "internal", "google", "azure"
        self.multilingual_google_api_key = settings.google_translate_api_key
        self.multilingual_azure_key = settings.azure_translator_key
        self.multilingual_azure_region = settings.azure_translator_region
        
        # Logging settings
        self.log_level = settings.log_level
        self.log_queries = settings.log_queries
        self.log_results = settings.log_results
        
        # Performance settings
        self.batch_size = settings.qu_batch_size
        self.max_query_length = settings.qu_max_query_length
        self.timeout_seconds = settings.qu_timeout
        
        # Cache settings
        self.enable_caching = settings.enable_caching
        self.cache_ttl_seconds = settings.cache_ttl_seconds
        self.cache_max_size = settings.cache_max_size
    
    def _load_defaults(self):
        """Load default configuration when unified config is not available"""
        # Pipeline settings
        self.enable_multilingual = True
        self.enable_intent_classification = True
        self.enable_entity_extraction = True
        self.enable_query_expansion = True
        
        # Confidence thresholds
        self.min_confidence_threshold = 0.3
        self.language_detection_threshold = 0.6
        self.intent_classification_threshold = 0.4
        self.entity_extraction_threshold = 0.5
        
        # Intent Classification settings
        self.intent_use_ml_model = False
        self.intent_ml_model_path = ""
        self.intent_keyword_weight = 0.6
        self.intent_pattern_weight = 0.4
        
        # Entity Extraction settings
        self.entity_overlap_strategy = "highest_confidence"
        self.entity_normalization_enabled = True
        self.entity_custom_patterns_path = ""
        
        # Query Expansion settings
        self.expansion_max_synonyms = 5
        self.expansion_max_related_terms = 3
        self.expansion_max_reformulations = 3
        self.expansion_use_embeddings = False
        self.expansion_embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
        self.expansion_similarity_threshold = 0.7
        
        # Multilingual settings
        self.multilingual_default_language = "english"
        self.multilingual_translation_service = "internal"
        self.multilingual_google_api_key = ""
        self.multilingual_azure_key = ""
        self.multilingual_azure_region = ""
        
        # Logging settings
        self.log_level = "INFO"
        self.log_queries = True
        self.log_results = False
        
        # Performance settings
        self.batch_size = 32
        self.max_query_length = 1000
        self.timeout_seconds = 30
        
        # Cache settings
        self.enable_caching = True
        self.cache_ttl_seconds = 3600
        self.cache_max_size = 1000
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            'pipeline': {
                'enable_multilingual': self.enable_multilingual,
                'enable_intent_classification': self.enable_intent_classification,
                'enable_entity_extraction': self.enable_entity_extraction,
                'enable_query_expansion': self.enable_query_expansion
            },
            'thresholds': {
                'min_confidence_threshold': self.min_confidence_threshold,
                'language_detection_threshold': self.language_detection_threshold,
                'intent_classification_threshold': self.intent_classification_threshold,
                'entity_extraction_threshold': self.entity_extraction_threshold
            },
            'intent_classification': {
                'use_ml_model': self.intent_use_ml_model,
                'ml_model_path': self.intent_ml_model_path,
                'keyword_weight': self.intent_keyword_weight,
                'pattern_weight': self.intent_pattern_weight
            },
            'entity_extraction': {
                'overlap_strategy': self.entity_overlap_strategy,
                'normalization_enabled': self.entity_normalization_enabled,
                'custom_patterns_path': self.entity_custom_patterns_path
            },
            'query_expansion': {
                'max_synonyms': self.expansion_max_synonyms,
                'max_related_terms': self.expansion_max_related_terms,
                'max_reformulations': self.expansion_max_reformulations,
                'use_embeddings': self.expansion_use_embeddings,
                'embedding_model': self.expansion_embedding_model,
                'similarity_threshold': self.expansion_similarity_threshold
            },
            'multilingual': {
                'default_language': self.multilingual_default_language,
                'translation_service': self.multilingual_translation_service,
                'google_api_key': self.multilingual_google_api_key,
                'azure_key': self.multilingual_azure_key,
                'azure_region': self.multilingual_azure_region
            },
            'logging': {
                'log_level': self.log_level,
                'log_queries': self.log_queries,
                'log_results': self.log_results
            },
            'performance': {
                'batch_size': self.batch_size,
                'max_query_length': self.max_query_length,
                'timeout_seconds': self.timeout_seconds
            },
            'cache': {
                'enable_caching': self.enable_caching,
                'cache_ttl_seconds': self.cache_ttl_seconds,
                'cache_max_size': self.cache_max_size
            }
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'QueryUnderstandingConfig':
        """Create config from dictionary"""
        config = cls()
        
        # Pipeline settings
        pipeline = config_dict.get('pipeline', {})
        config.enable_multilingual = pipeline.get('enable_multilingual', config.enable_multilingual)
        config.enable_intent_classification = pipeline.get('enable_intent_classification', config.enable_intent_classification)
        config.enable_entity_extraction = pipeline.get('enable_entity_extraction', config.enable_entity_extraction)
        config.enable_query_expansion = pipeline.get('enable_query_expansion', config.enable_query_expansion)
        
        # Thresholds
        thresholds = config_dict.get('thresholds', {})
        config.min_confidence_threshold = thresholds.get('min_confidence_threshold', config.min_confidence_threshold)
        config.language_detection_threshold = thresholds.get('language_detection_threshold', config.language_detection_threshold)
        config.intent_classification_threshold = thresholds.get('intent_classification_threshold', config.intent_classification_threshold)
        config.entity_extraction_threshold = thresholds.get('entity_extraction_threshold', config.entity_extraction_threshold)
        
        # Intent classification
        intent = config_dict.get('intent_classification', {})
        config.intent_use_ml_model = intent.get('use_ml_model', config.intent_use_ml_model)
        config.intent_ml_model_path = intent.get('ml_model_path', config.intent_ml_model_path)
        config.intent_keyword_weight = intent.get('keyword_weight', config.intent_keyword_weight)
        config.intent_pattern_weight = intent.get('pattern_weight', config.intent_pattern_weight)
        
        # Entity extraction
        entity = config_dict.get('entity_extraction', {})
        config.entity_overlap_strategy = entity.get('overlap_strategy', config.entity_overlap_strategy)
        config.entity_normalization_enabled = entity.get('normalization_enabled', config.entity_normalization_enabled)
        config.entity_custom_patterns_path = entity.get('custom_patterns_path', config.entity_custom_patterns_path)
        
        # Query expansion
        expansion = config_dict.get('query_expansion', {})
        config.expansion_max_synonyms = expansion.get('max_synonyms', config.expansion_max_synonyms)
        config.expansion_max_related_terms = expansion.get('max_related_terms', config.expansion_max_related_terms)
        config.expansion_max_reformulations = expansion.get('max_reformulations', config.expansion_max_reformulations)
        config.expansion_use_embeddings = expansion.get('use_embeddings', config.expansion_use_embeddings)
        config.expansion_embedding_model = expansion.get('embedding_model', config.expansion_embedding_model)
        config.expansion_similarity_threshold = expansion.get('similarity_threshold', config.expansion_similarity_threshold)
        
        # Multilingual
        multilingual = config_dict.get('multilingual', {})
        config.multilingual_default_language = multilingual.get('default_language', config.multilingual_default_language)
        config.multilingual_translation_service = multilingual.get('translation_service', config.multilingual_translation_service)
        config.multilingual_google_api_key = multilingual.get('google_api_key', config.multilingual_google_api_key)
        config.multilingual_azure_key = multilingual.get('azure_key', config.multilingual_azure_key)
        config.multilingual_azure_region = multilingual.get('azure_region', config.multilingual_azure_region)
        
        # Logging
        logging_config = config_dict.get('logging', {})
        config.log_level = logging_config.get('log_level', config.log_level)
        config.log_queries = logging_config.get('log_queries', config.log_queries)
        config.log_results = logging_config.get('log_results', config.log_results)
        
        # Performance
        performance = config_dict.get('performance', {})
        config.batch_size = performance.get('batch_size', config.batch_size)
        config.max_query_length = performance.get('max_query_length', config.max_query_length)
        config.timeout_seconds = performance.get('timeout_seconds', config.timeout_seconds)
        
        # Cache
        cache = config_dict.get('cache', {})
        config.enable_caching = cache.get('enable_caching', config.enable_caching)
        config.cache_ttl_seconds = cache.get('cache_ttl_seconds', config.cache_ttl_seconds)
        config.cache_max_size = cache.get('cache_max_size', config.cache_max_size)
        
        return config
    
    @classmethod
    def from_env(cls) -> 'QueryUnderstandingConfig':
        """Create config from environment variables"""
        config = cls()
        
        # Pipeline settings
        config.enable_multilingual = os.getenv('QU_ENABLE_MULTILINGUAL', 'true').lower() == 'true'
        config.enable_intent_classification = os.getenv('QU_ENABLE_INTENT', 'true').lower() == 'true'
        config.enable_entity_extraction = os.getenv('QU_ENABLE_ENTITIES', 'true').lower() == 'true'
        config.enable_query_expansion = os.getenv('QU_ENABLE_EXPANSION', 'true').lower() == 'true'
        
        # Thresholds
        config.min_confidence_threshold = float(os.getenv('QU_MIN_CONFIDENCE', '0.3'))
        config.language_detection_threshold = float(os.getenv('QU_LANG_THRESHOLD', '0.6'))
        config.intent_classification_threshold = float(os.getenv('QU_INTENT_THRESHOLD', '0.4'))
        config.entity_extraction_threshold = float(os.getenv('QU_ENTITY_THRESHOLD', '0.5'))
        
        # ML model settings
        config.intent_use_ml_model = os.getenv('QU_INTENT_USE_ML', 'false').lower() == 'true'
        config.intent_ml_model_path = os.getenv('QU_INTENT_MODEL_PATH', '')
        
        # Expansion settings
        config.expansion_use_embeddings = os.getenv('QU_EXPANSION_USE_EMBEDDINGS', 'false').lower() == 'true'
        config.expansion_embedding_model = os.getenv('QU_EXPANSION_MODEL', config.expansion_embedding_model)
        
        # Translation API keys
        config.multilingual_google_api_key = os.getenv('GOOGLE_TRANSLATE_API_KEY', '')
        config.multilingual_azure_key = os.getenv('AZURE_TRANSLATOR_KEY', '')
        config.multilingual_azure_region = os.getenv('AZURE_TRANSLATOR_REGION', '')
        
        # Performance settings
        config.batch_size = int(os.getenv('QU_BATCH_SIZE', '32'))
        config.max_query_length = int(os.getenv('QU_MAX_QUERY_LENGTH', '1000'))
        config.timeout_seconds = int(os.getenv('QU_TIMEOUT', '30'))
        
        # Logging
        config.log_level = os.getenv('QU_LOG_LEVEL', 'INFO')
        config.log_queries = os.getenv('QU_LOG_QUERIES', 'true').lower() == 'true'
        config.log_results = os.getenv('QU_LOG_RESULTS', 'false').lower() == 'true'
        
        return config

# Default configurations for different environments
DEFAULT_CONFIGS = {
    'development': {
        'pipeline': {
            'enable_multilingual': True,
            'enable_intent_classification': True,
            'enable_entity_extraction': True,
            'enable_query_expansion': True
        },
        'thresholds': {
            'min_confidence_threshold': 0.2,  # Lower for development
            'language_detection_threshold': 0.5,
            'intent_classification_threshold': 0.3,
            'entity_extraction_threshold': 0.4
        },
        'logging': {
            'log_level': 'DEBUG',
            'log_queries': True,
            'log_results': True
        },
        'performance': {
            'timeout_seconds': 60  # Longer timeout for development
        }
    },
    'production': {
        'pipeline': {
            'enable_multilingual': True,
            'enable_intent_classification': True,
            'enable_entity_extraction': True,
            'enable_query_expansion': True
        },
        'thresholds': {
            'min_confidence_threshold': 0.4,  # Higher for production
            'language_detection_threshold': 0.7,
            'intent_classification_threshold': 0.5,
            'entity_extraction_threshold': 0.6
        },
        'logging': {
            'log_level': 'INFO',
            'log_queries': False,  # Don't log queries in production for privacy
            'log_results': False
        },
        'performance': {
            'timeout_seconds': 15  # Shorter timeout for production
        },
        'cache': {
            'enable_caching': True,
            'cache_ttl_seconds': 7200,  # 2 hours
            'cache_max_size': 5000
        }
    },
    'testing': {
        'pipeline': {
            'enable_multilingual': True,
            'enable_intent_classification': True,
            'enable_entity_extraction': True,
            'enable_query_expansion': True
        },
        'thresholds': {
            'min_confidence_threshold': 0.1,  # Very low for testing
            'language_detection_threshold': 0.3,
            'intent_classification_threshold': 0.2,
            'entity_extraction_threshold': 0.3
        },
        'logging': {
            'log_level': 'DEBUG',
            'log_queries': True,
            'log_results': True
        },
        'performance': {
            'timeout_seconds': 5,  # Short timeout for tests
            'batch_size': 8
        },
        'cache': {
            'enable_caching': False  # Disable caching for tests
        }
    }
}

def get_config(environment: str = 'development') -> QueryUnderstandingConfig:
    """Get configuration for specified environment"""
    if environment in DEFAULT_CONFIGS:
        return QueryUnderstandingConfig.from_dict(DEFAULT_CONFIGS[environment])
    else:
        # Try to load from environment variables
        return QueryUnderstandingConfig.from_env()

def load_config_from_file(config_path: str) -> QueryUnderstandingConfig:
    """Load configuration from JSON or YAML file"""
    import json
    
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_file, 'r', encoding='utf-8') as f:
        if config_file.suffix.lower() == '.json':
            config_dict = json.load(f)
        elif config_file.suffix.lower() in ['.yml', '.yaml']:
            try:
                import yaml
                config_dict = yaml.safe_load(f)
            except ImportError:
                raise ImportError("PyYAML is required to load YAML config files")
        else:
            raise ValueError(f"Unsupported config file format: {config_file.suffix}")
    
    return QueryUnderstandingConfig.from_dict(config_dict)

# Insurance domain specific configurations
INSURANCE_DOMAIN_CONFIG = {
    'intent_classification': {
        'insurance_specific_patterns': True,
        'policy_intent_boost': 1.2,
        'claims_intent_boost': 1.1,
        'pricing_intent_boost': 1.0
    },
    'entity_extraction': {
        'insurance_entity_types': [
            'policy_number', 'amount', 'date', 'person_name',
            'coverage_type', 'insurance_company', 'vehicle_info',
            'medical_condition', 'location', 'percentage'
        ],
        'policy_number_patterns': [
            r'[A-Z]{2,4}\d{6,10}',  # Standard policy number format
            r'\d{10,15}',  # Numeric policy numbers
            r'[A-Z]\d{8,12}'  # Alpha-numeric policy numbers
        ]
    },
    'query_expansion': {
        'insurance_synonyms': {
            'premium': ['cost', 'price', 'payment', 'fee'],
            'claim': ['settlement', 'reimbursement', 'payout'],
            'coverage': ['protection', 'benefit', 'insurance'],
            'policy': ['plan', 'scheme', 'contract']
        },
        'insurance_related_terms': {
            'life_insurance': ['term_life', 'whole_life', 'endowment', 'ulip'],
            'health_insurance': ['medical', 'hospitalization', 'critical_illness'],
            'motor_insurance': ['car', 'vehicle', 'auto', 'bike', 'two_wheeler'],
            'home_insurance': ['property', 'house', 'dwelling']
        }
    }
}

# Example usage
if __name__ == "__main__":
    # Create default config
    config = QueryUnderstandingConfig()
    print("Default Configuration:")
    print(json.dumps(config.to_dict(), indent=2))
    
    # Create development config
    dev_config = get_config('development')
    print("\nDevelopment Configuration:")
    print(f"Log Level: {dev_config.log_level}")
    print(f"Min Confidence: {dev_config.min_confidence_threshold}")
    
    # Create production config
    prod_config = get_config('production')
    print("\nProduction Configuration:")
    print(f"Log Level: {prod_config.log_level}")
    print(f"Min Confidence: {prod_config.min_confidence_threshold}")
    print(f"Cache Enabled: {prod_config.enable_caching}")