"""Configuration settings for the Insurance Document Processing System

This module provides backward compatibility with the old configuration system
while using the new unified configuration manager.
"""

from src.core.config_manager import get_settings, get_config_manager, UnifiedSettings

# Get the unified settings instance
settings = get_settings()

# Backward compatibility - expose the Settings class
Settings = UnifiedSettings

# Expose config manager for advanced usage
config_manager = get_config_manager()
