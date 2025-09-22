"""
Configuration Package for Alanis Healthcare System
===================================================
This module handles all configuration and environment variables
"""

from .settings import settings, get_settings, Settings

# Export the main settings instance and helper functions
__all__ = [
    "settings",      # The singleton settings instance
    "get_settings",  # Function to get cached settings
    "Settings"       # The Settings class for type hints
]

# Optional: Validate configuration on import


def validate_config():
    """Validate that all required configuration is present"""
    required_fields = [
        "DATABASE_URL",
        "LLM_PROVIDER",
        "DEFAULT_COUNTRY"
    ]

    for field in required_fields:
        if not hasattr(settings, field):
            raise ValueError(f"Missing required configuration: {field}")

    # Validate LLM configuration
    if settings.ENABLE_LLM and not settings.LLM_API_KEY:
        print("Warning: LLM is enabled but no API key is configured")

    return True


# Run validation when module is imported
try:
    validate_config()
    print("✓ Configuration loaded successfully")
except Exception as e:
    print(f"✗ Configuration error: {e}")
    raise
