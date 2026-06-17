"""
Configuration Package for Alanis Healthcare System
===================================================
This module handles all configuration and environment variables
"""

import logging

from .settings import settings, get_settings, Settings

logger = logging.getLogger(__name__)

__all__ = [
    "settings",
    "get_settings",
    "Settings"
]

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

    if settings.ENABLE_LLM and not settings.LLM_API_KEY:
        logger.warning("LLM is enabled but no API key is configured")

    return True

try:
    validate_config()
    logger.info("Configuration loaded successfully")
except Exception as exc:
    logger.error("Configuration error: %s", exc)
    raise
