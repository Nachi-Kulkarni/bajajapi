"""Migration script to replace brittle LiteLLM monkey-patching with clean interface.

This script helps migrate from the fragile litellm_patch.py approach to the new
clean LLM interface that doesn't require runtime monkey-patching.
"""

import os
import sys
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

# Import our clean interface
from .clean_llm_interface import (
    LLMFactory, 
    create_clean_llm, 
    create_dspy_compatible_llm,
    LLMMessage,
    LLMResponse
)


class LLMMigrationHelper:
    """Helper class to migrate from old wrapper to new clean interface."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.migration_log = []
    
    def migrate_litellm_wrapper_usage(self, old_wrapper_instance) -> Any:
        """Migrate from old LiteLLMCompatibilityWrapper to new clean interface.
        
        Args:
            old_wrapper_instance: Instance of the old wrapper
            
        Returns:
            New clean LLM provider instance
        """
        try:
            # Extract configuration from old wrapper
            model = getattr(old_wrapper_instance, 'model', 'deepseek/deepseek-chat-v3-0324:free3-0324:free3-0324:free')
            api_key = getattr(old_wrapper_instance, 'api_key', None)
            
            # Create new clean provider
            new_provider = create_clean_llm(
                model=model,
                provider="openrouter",
                api_key=api_key
            )
            
            self.migration_log.append(f"Migrated wrapper for model: {model}")
            return new_provider
            
        except Exception as e:
            self.logger.error(f"Migration failed: {e}")
            raise
    
    def convert_old_messages_format(self, old_messages: List[Dict[str, str]]) -> List[LLMMessage]:
        """Convert old message format to new LLMMessage format.
        
        Args:
            old_messages: List of dict messages in old format
            
        Returns:
            List of LLMMessage instances
        """
        return [
            LLMMessage(role=msg.get('role', 'user'), content=msg.get('content', ''))
            for msg in old_messages
        ]
    
    def create_backward_compatible_wrapper(self, model: str = "deepseek/deepseek-chat-v3-0324:free3-0324:free3-0324:free", 
                                         api_key: Optional[str] = None,
                                         **kwargs):
        """Create a backward-compatible wrapper that mimics the old interface.
        
        This helps with gradual migration by providing the same API surface.
        """
        
        class BackwardCompatibleWrapper:
            """Wrapper that provides old API but uses new clean implementation."""
            
            def __init__(self, model: str, api_key: Optional[str] = None, **kwargs):
                self.model = model
                self.api_key = api_key
                self._provider = create_clean_llm(
                    model=model,
                    provider="openrouter",
                    api_key=api_key
                )
                self._migration_helper = LLMMigrationHelper()
            
            def complete(self, messages: List[Dict[str, str]], **kwargs) -> Dict[str, Any]:
                """Backward-compatible complete method."""
                # Convert old format to new format
                llm_messages = self._migration_helper.convert_old_messages_format(messages)
                
                # Call new provider
                response = self._provider.complete(llm_messages, **kwargs)
                
                # Convert back to old format for compatibility
                return {
                    'choices': [{
                        'message': {
                            'content': response.content,
                            'role': 'assistant'
                        },
                        'finish_reason': response.metadata.get('finish_reason', 'stop') if response.metadata else 'stop'
                    }],
                    'model': response.model,
                    'usage': response.usage or {},
                    'id': response.metadata.get('response_id', 'unknown') if response.metadata else 'unknown'
                }
            
            def create_dspy_llm(self):
                """Create DSPy LLM using new clean interface."""
                return create_dspy_compatible_llm(
                    model=self.model,
                    provider="openrouter",
                    api_key=self.api_key
                )
            
            def test_connection(self) -> bool:
                """Test connection using new provider."""
                return self._provider.test_connection()
        
        return BackwardCompatibleWrapper(model=model, api_key=api_key, **kwargs)
    
    def validate_migration(self, old_wrapper, new_provider) -> bool:
        """Validate that migration was successful.
        
        Args:
            old_wrapper: Old wrapper instance
            new_provider: New provider instance
            
        Returns:
            True if migration is valid
        """
        try:
            # Test basic functionality
            test_messages = [LLMMessage(role="user", content="Hello")]
            response = new_provider.complete(test_messages, max_tokens=10)
            
            if response and response.content:
                self.migration_log.append("Migration validation successful")
                return True
            else:
                self.migration_log.append("Migration validation failed: No response content")
                return False
                
        except Exception as e:
            self.migration_log.append(f"Migration validation failed: {e}")
            return False
    
    def get_migration_report(self) -> str:
        """Get a report of the migration process."""
        return "\n".join(self.migration_log)


def create_compatible_llm_replacement(model: str = "deepseek/deepseek-chat",
                                     enable_caching: bool = False,
                                     **kwargs):
    """Drop-in replacement for the old create_compatible_llm function.
    
    This function provides the same API as the old function but uses the new
    clean implementation without monkey-patching.
    
    Args:
        model: Model identifier
        enable_caching: Ignored (caching handled differently in new implementation)
        **kwargs: Additional arguments
        
    Returns:
        Backward-compatible wrapper instance
    """
    migration_helper = LLMMigrationHelper()
    
    # Log the migration
    migration_helper.migration_log.append(
        f"Replacing old create_compatible_llm call for model: {model}"
    )
    
    # Create backward-compatible wrapper
    return migration_helper.create_backward_compatible_wrapper(
        model=model,
        **kwargs
    )


def remove_monkey_patching_dependencies():
    """Remove or disable monkey-patching dependencies.
    
    This function helps clean up the old brittle dependencies.
    """
    logger = logging.getLogger(__name__)
    
    # Set environment variables to disable problematic features
    os.environ['LITELLM_CACHE'] = 'False'
    os.environ['LITELLM_LOG'] = 'CRITICAL'
    os.environ['LITELLM_SUCCESS_CALLBACK'] = ''
    os.environ['LITELLM_FAILURE_CALLBACK'] = ''
    os.environ['LITELLM_DISABLE_LOGGING'] = 'True'
    
    # Try to disable LiteLLM caching and logging at the module level
    try:
        import litellm
        # Disable caching
        litellm.cache = None
        # Set log level to suppress errors
        litellm.set_verbose = False
        logger.info("Successfully disabled LiteLLM caching and verbose logging")
    except ImportError:
        logger.info("LiteLLM not imported, skipping module-level configuration")
    except Exception as e:
        logger.warning(f"Could not fully disable LiteLLM features: {e}")
    
    # Suppress warnings that were previously handled by monkey-patching
    import warnings
    warnings.filterwarnings("ignore", message=".*__annotations__.*")
    warnings.filterwarnings("ignore", category=UserWarning, module="litellm")
    
    logger.info("Disabled monkey-patching dependencies and configured clean environment")


def migration_status_check() -> Dict[str, Any]:
    """Check the status of the migration from old to new interface.
    
    Returns:
        Dictionary with migration status information
    """
    status = {
        'clean_interface_available': False,
        'old_patches_detected': False,
        'migration_recommended': False,
        'issues': []
    }
    
    try:
        # Check if clean interface is working
        test_provider = create_clean_llm(model="deepseek/deepseek-chat")
        status['clean_interface_available'] = True
    except Exception as e:
        status['issues'].append(f"Clean interface not available: {e}")
    
    # Check if old patches are still being used
    try:
        import sys
        if 'litellm_patch' in sys.modules:
            status['old_patches_detected'] = True
            status['issues'].append("Old monkey-patching module still loaded")
    except:
        pass
    
    # Determine if migration is recommended
    if status['clean_interface_available'] and status['old_patches_detected']:
        status['migration_recommended'] = True
        status['issues'].append("Migration to clean interface is recommended")
    
    return status


if __name__ == "__main__":
    # Run migration status check when script is executed
    status = migration_status_check()
    print("Migration Status Check:")
    for key, value in status.items():
        print(f"  {key}: {value}")