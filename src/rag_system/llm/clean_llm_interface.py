"""Clean LLM Interface - Replaces brittle monkey-patching with proper abstraction.

This module provides a clean, maintainable interface for LLM operations without
relying on internal monkey-patching or fragile compatibility workarounds.
"""

import os
import logging
from typing import Any, Dict, List, Optional, Union
from abc import ABC, abstractmethod
from dataclasses import dataclass
import json

# Use OpenAI SDK directly for better Python 3.12 compatibility
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

# DSPy import
try:
    import dspy
except ImportError:
    dspy = None


@dataclass
class LLMResponse:
    """Standardized response format for all LLM operations."""
    content: str
    model: str
    usage: Optional[Dict[str, int]] = None
    metadata: Optional[Dict[str, Any]] = None
    raw_response: Optional[Any] = None


@dataclass
class LLMMessage:
    """Standardized message format."""
    role: str  # 'user', 'assistant', 'system'
    content: str


class LLMInterface(ABC):
    """Abstract base class for LLM implementations."""
    
    @abstractmethod
    def complete(self, messages: List[LLMMessage], **kwargs) -> LLMResponse:
        """Generate a completion for the given messages."""
        pass
    
    @abstractmethod
    def test_connection(self) -> bool:
        """Test if the LLM service is accessible."""
        pass


class OpenAILLMProvider(LLMInterface):
    """Clean OpenAI provider without monkey-patching dependencies."""
    
    def __init__(self, 
                 model: str = "qwen/qwen3-coder",
                 api_key: Optional[str] = None,
                 base_url: Optional[str] = None,
                 timeout: int = 30):
        """
        Initialize OpenAI provider.
        
        Args:
            model: Model identifier
            api_key: OpenAI API key
            base_url: Custom base URL (for OpenRouter, etc.)
            timeout: Request timeout in seconds
        """
        if OpenAI is None:
            raise ImportError("OpenAI package not installed. Run: pip install openai")
            
        self.model = model
        self.timeout = timeout
        
        # Initialize OpenAI client
        self.client = OpenAI(
            api_key=api_key or os.getenv('OPENAI_API_KEY') or os.getenv('OPENROUTER_API_KEY'),
            base_url=base_url or os.getenv('OPENAI_BASE_URL'),
            timeout=timeout
        )
        
        self.logger = logging.getLogger(__name__)
    
    def complete(self, messages: List[LLMMessage], **kwargs) -> LLMResponse:
        """Generate completion using OpenAI API."""
        try:
            # Convert our message format to OpenAI format
            openai_messages = [
                {"role": msg.role, "content": msg.content}
                for msg in messages
            ]
            
            # Make the API call
            response = self.client.chat.completions.create(
                model=self.model,
                messages=openai_messages,
                temperature=kwargs.get('temperature', 0.7),
                max_tokens=kwargs.get('max_tokens', 1000),
                top_p=kwargs.get('top_p', 1.0),
                frequency_penalty=kwargs.get('frequency_penalty', 0.0),
                presence_penalty=kwargs.get('presence_penalty', 0.0),
                **{k: v for k, v in kwargs.items() if k not in [
                    'temperature', 'max_tokens', 'top_p', 'frequency_penalty', 'presence_penalty'
                ]}
            )
            
            # Extract response content
            content = response.choices[0].message.content or ""
            
            # Build usage info
            usage = None
            if hasattr(response, 'usage') and response.usage:
                usage = {
                    'prompt_tokens': response.usage.prompt_tokens,
                    'completion_tokens': response.usage.completion_tokens,
                    'total_tokens': response.usage.total_tokens
                }
            
            return LLMResponse(
                content=content,
                model=self.model,
                usage=usage,
                metadata={
                    'finish_reason': response.choices[0].finish_reason,
                    'response_id': response.id
                },
                raw_response=response
            )
            
        except Exception as e:
            self.logger.error(f"OpenAI completion failed: {e}")
            raise
    
    def test_connection(self) -> bool:
        """Test OpenAI API connection."""
        try:
            test_messages = [LLMMessage(role="user", content="Hello")]
            response = self.complete(test_messages, max_tokens=5)
            return bool(response.content)
        except Exception as e:
            self.logger.error(f"Connection test failed: {e}")
            return False


class OpenRouterLLMProvider(OpenAILLMProvider):
    """OpenRouter provider using OpenAI-compatible interface."""
    
    def __init__(self, 
                 model: str = "deepseek/deepseek-chat",
                 api_key: Optional[str] = None,
                 timeout: int = 30):
        """
        Initialize OpenRouter provider.
        
        Args:
            model: OpenRouter model identifier
            api_key: OpenRouter API key
            timeout: Request timeout in seconds
        """
        super().__init__(
            model=model,
            api_key=api_key or os.getenv('OPENROUTER_API_KEY'),
            base_url="https://openrouter.ai/api/v1",
            timeout=timeout
        )


class DSPyLLMAdapter:
    """Adapter to use our clean LLM interface with DSPy."""
    
    def __init__(self, llm_provider: LLMInterface):
        """Initialize adapter with an LLM provider."""
        self.provider = llm_provider
        self.logger = logging.getLogger(__name__)
    
    def create_dspy_llm(self) -> Optional[Any]:
        """Create a DSPy-compatible LLM instance."""
        if dspy is None:
            self.logger.warning("DSPy not available, skipping DSPy LLM creation")
            return None
            
        try:
            # For OpenRouter models, ensure proper formatting
            model_name = self.provider.model
            if isinstance(self.provider, OpenRouterLLMProvider):
                if not model_name.startswith("openrouter/"):
                    model_name = f"openrouter/{model_name}"
            
            # Create DSPy LLM with our provider's configuration
            if hasattr(self.provider, 'client') and hasattr(self.provider.client, '_api_key'):
                api_key = self.provider.client._api_key
            else:
                api_key = os.getenv('OPENROUTER_API_KEY') or os.getenv('OPENAI_API_KEY')
            
            llm = dspy.LM(
                model=model_name,
                api_key=api_key,
                # Don't enable caching to avoid compatibility issues
            )
            
            return llm
            
        except Exception as e:
            self.logger.error(f"Failed to create DSPy LLM: {e}")
            return None


class LLMFactory:
    """Factory for creating LLM providers without brittle dependencies."""
    
    @staticmethod
    def create_provider(provider_type: str = "openrouter", **kwargs) -> LLMInterface:
        """Create an LLM provider instance.
        
        Args:
            provider_type: Type of provider ('openai', 'openrouter')
            **kwargs: Provider-specific configuration
            
        Returns:
            Configured LLM provider
        """
        if provider_type.lower() == "openai":
            return OpenAILLMProvider(**kwargs)
        elif provider_type.lower() == "openrouter":
            return OpenRouterLLMProvider(**kwargs)
        else:
            raise ValueError(f"Unknown provider type: {provider_type}")
    
    @staticmethod
    def create_compatible_llm(model: str = "deepseek/deepseek-chat", 
                            provider_type: str = "openrouter",
                            **kwargs) -> LLMInterface:
        """Create a compatible LLM instance - replacement for old wrapper.
        
        Args:
            model: Model identifier
            provider_type: Provider type
            **kwargs: Additional configuration
            
        Returns:
            Clean LLM provider instance
        """
        return LLMFactory.create_provider(
            provider_type=provider_type,
            model=model,
            **kwargs
        )


# Convenience functions for backward compatibility
def create_clean_llm(model: str = "deepseek/deepseek-chat", 
                    provider: str = "openrouter",
                    **kwargs) -> LLMInterface:
    """Create a clean LLM instance without monkey-patching.
    
    This replaces the old LiteLLMCompatibilityWrapper with a clean implementation.
    """
    return LLMFactory.create_compatible_llm(
        model=model,
        provider_type=provider,
        **kwargs
    )


def create_dspy_compatible_llm(model: str = "deepseek/deepseek-chat",
                              provider: str = "openrouter",
                              **kwargs) -> Optional[Any]:
    """Create a DSPy-compatible LLM without brittle dependencies."""
    llm_provider = create_clean_llm(model=model, provider=provider, **kwargs)
    adapter = DSPyLLMAdapter(llm_provider)
    return adapter.create_dspy_llm()