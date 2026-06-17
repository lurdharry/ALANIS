"""
Configuration Schema for Alanis Healthcare System
==================================================
Defines configuration structure and types.
All values come from environment variables (docker-compose, k8s, etc.)
"""

import logging
from functools import lru_cache
from typing import Optional, List

from pydantic_settings import BaseSettings

logger = logging.getLogger(__name__)

class Settings(BaseSettings):
    """
    Configuration schema - all values from environment
    """

    APP_NAME: str
    VERSION: str
    ENVIRONMENT: str
    DEBUG: bool

    API_PREFIX: str
    HOST: str
    PORT: int
    WORKERS: int

    DATABASE_URL: str

    REDIS_URL: str

    SECRET_KEY: str

    LLM_PROVIDER: str
    LLM_MODEL: str
    LLM_API_KEY: Optional[str] = None

    ENABLE_CACHE: bool
    ENABLE_LLM: bool

    LOG_LEVEL: str

    DEFAULT_COUNTRY: str = "Nigeria"
    SUPPORTED_LANGUAGES: List[str] = ["en", "ha", "yo", "ig"]

    class Config:
        case_sensitive = True

    def model_post_init(self, __context) -> None:
        """Validation after loading from environment"""
        if not self.APP_NAME.strip():
            raise ValueError("APP_NAME cannot be empty")

        if not self.DATABASE_URL.strip():
            raise ValueError("DATABASE_URL cannot be empty")

        if not self.SECRET_KEY.strip():
            raise ValueError("SECRET_KEY cannot be empty")

        if self.LLM_API_KEY and self.LLM_API_KEY.strip() and not self.ENABLE_LLM:
            object.__setattr__(self, 'ENABLE_LLM', True)

        if self.DEBUG:
            database = (
                self.DATABASE_URL.split('@')[-1]
                if '@' in self.DATABASE_URL else 'configured'
            )
            logger.debug("All settings loaded from Docker environment:")
            logger.debug("   App: %s v%s", self.APP_NAME, self.VERSION)
            logger.debug("   Environment: %s", self.ENVIRONMENT)
            logger.debug("   Host: %s:%s", self.HOST, self.PORT)
            logger.debug("   Database: %s", database)
            logger.debug(
                "   LLM: %s", "Enabled" if self.ENABLE_LLM else "Disabled")
            logger.debug(
                "   Cache: %s", "Enabled" if self.ENABLE_CACHE else "Disabled")

@lru_cache()
def get_settings() -> Settings:
    return Settings()

settings = get_settings()
