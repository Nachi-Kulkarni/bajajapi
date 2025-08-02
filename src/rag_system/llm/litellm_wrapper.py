import os
import logging
import warnings
from typing import Any, Dict, List, Optional
from contextlib import contextmanager

# NEW: Use clean interface instead of brittle monkey-patching
from .clean_llm_interface import create_clean_llm, create_dspy_compatible_llm, LLMMessage
from .llm_migration import create_compatible_llm_replacement, remove_monkey_patching_dependencies

# Remove monkey-patching dependencies
remove_monkey_patching_dependencies()

# Keep DSPy import for backward compatibility
try:
    import dspy
except ImportError:
    dspy = None

# Keep litellm import as fallback, but don't use problematic features
try:
    from litellm import completion
except ImportError:
    completion = None

class LiteLLMCompatibilityWrapper:
    """
    UPDATED: Clean wrapper that uses proper abstraction instead of monkey-patching.
    
    This wrapper now provides:
    - Clean LLM interface without internal monkey-patching
    - Backward compatibility with existing code
    - Proper error handling without brittle workarounds
    - Maintainable architecture
    """
    
    def __init__(self, 
                 model: str = "deepseek/deepseek-chat",
                 api_key: Optional[str] = None,
                 enable_caching: bool = False,
                 log_level: str = "ERROR"):
        """
        Initialize the wrapper with clean interface.
        
        Args:
            model: The model identifier
            api_key: API key for the service
            enable_caching: Ignored (handled by clean interface)
            log_level: Logging level
        """
        self.model = model
        self.api_key = api_key or os.getenv('OPENROUTER_API_KEY')
        
        # Use clean interface instead of monkey-patching
        self._clean_provider = create_clean_llm(
            model=model,
            provider="openrouter",
            api_key=self.api_key
        )
        
        # Set up logging
        self._setup_logging(log_level)
        
    def _setup_logging(self, log_level: str = "ERROR"):
        """
        Set up clean logging without brittle error suppression.
        """
        self.logger = logging.getLogger(__name__)
        
        # Set log level
        level = getattr(logging, log_level.upper(), logging.ERROR)
        self.logger.setLevel(level)
        
    def complete(self, messages: List[Dict[str, str]], **kwargs) -> Dict[str, Any]:
        """
        Make a completion request using clean interface (no monkey-patching).
        
        Args:
            messages: List of message dictionaries
            **kwargs: Additional arguments for the completion
            
        Returns:
            Completion response dictionary in old format for compatibility
        """
        try:
            # Convert old message format to new clean format
            llm_messages = [
                LLMMessage(role=msg.get('role', 'user'), content=msg.get('content', ''))
                for msg in messages
            ]
            
            # Use clean provider
            response = self._clean_provider.complete(llm_messages, **kwargs)
            
            # Convert back to old format for backward compatibility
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
                
        except Exception as e:
            self.logger.error(f"LLM completion error: {e}")
            raise
            
    def create_dspy_llm(self):
        """
        Create a DSPy LLM instance using clean interface.
        
        Returns:
            Configured DSPy LLM instance or None if DSPy not available
        """
        if dspy is None:
            self.logger.warning("DSPy not available")
            return None
            
        try:
            # Use clean interface to create DSPy LLM
            return create_dspy_compatible_llm(
                model=self.model,
                provider="openrouter",
                api_key=self.api_key
            )
        except Exception as e:
            self.logger.error(f"Failed to create DSPy LLM: {e}")
            return None
        
    def test_connection(self) -> bool:
        """
        Test the connection using clean interface.
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            return self._clean_provider.test_connection()
            
        except Exception as e:
            self.logger.error(f"Connection test failed: {e}")
            return False

# Convenience function for quick setup - UPDATED to use clean interface
def create_compatible_llm(model: str = "deepseek/deepseek-chat",
                         enable_caching: bool = False) -> LiteLLMCompatibilityWrapper:
    """
    Create a clean LLM wrapper without brittle monkey-patching.
    
    Args:
        model: Model identifier
        enable_caching: Ignored (handled by clean interface)
        
    Returns:
        Clean LiteLLM wrapper instance using proper abstraction
    """
    return LiteLLMCompatibilityWrapper(
        model=model,
        enable_caching=enable_caching,
        log_level="ERROR"
    )
