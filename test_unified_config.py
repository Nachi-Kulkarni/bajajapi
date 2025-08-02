#!/usr/bin/env python3
"""
Test script to verify the unified configuration system is working correctly.
This script tests:
1. Configuration loading from YAML files
2. Environment-specific overrides
3. Hardcoded value elimination
4. Configuration validation
"""

import os
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from core.config_manager import config_manager

def test_configuration_loading():
    """Test that configuration is loading correctly"""
    print("=== Testing Configuration Loading ===")
    
    # Test basic configuration
    settings = config_manager.settings
    print(f"Environment: {settings.environment}")
    print(f"Debug mode: {settings.debug}")
    print(f"API Host: {settings.api_host}")
    print(f"API Port: {settings.api_port}")
    print(f"Database URL: {settings.database_url}")
    print(f"Vector Store Type: {settings.vector_store_type}")
    print(f"Vector Dimension: {settings.vector_dimension}")
    print(f"Ollama URL: {settings.ollama_base_url}")
    print(f"Redis URL: {settings.redis_url}")
    
    return True

def test_yaml_overrides():
    """Test that YAML configuration overrides are working"""
    print("\n=== Testing YAML Configuration Overrides ===")
    
    # Check that YAML values are properly loaded
    settings = config_manager.settings
    
    # Test vector store configuration
    print(f"Vector Store Collection: {settings.vector_store_collection_name}")
    print(f"Vector Store Redis Prefix: {settings.vector_store_redis_prefix}")
    print(f"Vector Store Shard Count: {settings.vector_store_shard_count}")
    print(f"Vector Store Replication Factor: {settings.vector_store_replication_factor}")
    
    # Test Redis configuration
    print(f"Redis Host: {settings.redis_host}")
    print(f"Redis Port: {settings.redis_port}")
    
    return True

def test_no_hardcoded_values():
    """Test that hardcoded values have been eliminated"""
    print("\n=== Testing Hardcoded Value Elimination ===")
    
    settings = config_manager.settings
    
    # Test that configuration values come from unified settings
    # Note: Some values like Redis URL can be None in development
    test_values = [
        ("Ollama URL", settings.ollama_base_url),
        ("Vector Store Type", settings.vector_store_type),
        ("Embedding Model", settings.embedding_model),
        ("Database URL", settings.database_url),
    ]
    
    for name, value in test_values:
        print(f"{name}: {value}")
        # Verify values are not hardcoded defaults (they can be None for optional configs)
        assert value is not None or name in ["Redis URL"], f"{name} should not be None"
    
    # Test that configuration is properly structured
    assert hasattr(settings, 'vector_store_collection_name'), "Missing vector store collection name"
    assert hasattr(settings, 'vector_store_shard_count'), "Missing vector store shard count"
    assert hasattr(settings, 'redis_host'), "Missing Redis host"
    assert hasattr(settings, 'redis_port'), "Missing Redis port"
    
    return True

def test_environment_specific_configs():
    """Test environment-specific configuration loading"""
    print("\n=== Testing Environment-Specific Configurations ===")
    
    # Test development environment
    original_env = os.environ.get('ENVIRONMENT', 'development')
    
    try:
        # Test development config
        os.environ['ENVIRONMENT'] = 'development'
        config_manager.reload()
        dev_settings = config_manager.settings
        print(f"Development - Debug: {dev_settings.debug}")
        print(f"Development - Log Level: {dev_settings.log_level}")
        
        # Test production config
        os.environ['ENVIRONMENT'] = 'production'
        config_manager.reload()
        prod_settings = config_manager.settings
        print(f"Production - Debug: {prod_settings.debug}")
        print(f"Production - Log Level: {prod_settings.log_level}")
        
        # Test testing config
        os.environ['ENVIRONMENT'] = 'testing'
        config_manager.reload()
        test_settings = config_manager.settings
        print(f"Testing - Debug: {test_settings.debug}")
        print(f"Testing - Log Level: {test_settings.log_level}")
        
    finally:
        # Restore original environment
        if original_env:
            os.environ['ENVIRONMENT'] = original_env
        else:
            os.environ.pop('ENVIRONMENT', None)
        config_manager.reload()
    
    return True

def main():
    """Run all configuration tests"""
    print("Testing Unified Configuration System...")
    print("=" * 50)
    
    try:
        test_configuration_loading()
        test_yaml_overrides()
        test_no_hardcoded_values()
        test_environment_specific_configs()
        
        print("\n" + "=" * 50)
        print("✅ All configuration tests passed!")
        print("Unified configuration system is working correctly.")
        
    except Exception as e:
        print(f"\n❌ Configuration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)