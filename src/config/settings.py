"""
Configuration Schema for Alanis Healthcare System
==================================================
Defines configuration structure and types.
All values come from environment variables (docker-compose, k8s, etc.)
"""

from functools import lru_cache
from typing import Optional, List


from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Configuration schema - all values from environment
    """

    # App Info
    APP_NAME: str
    VERSION: str
    ENVIRONMENT: str  # development, staging, production
    DEBUG: bool

    # API Settings
    API_PREFIX: str
    HOST: str
    PORT: int
    WORKERS: int

    # Database
    DATABASE_URL: str

    # Cache
    REDIS_URL: str

    # Security
    SECRET_KEY: str

    # LLM
    LLM_PROVIDER: str
    LLM_MODEL: str
    LLM_API_KEY: Optional[str] = None

    # Features
    ENABLE_CACHE: bool
    ENABLE_LLM: bool

    LOG_LEVEL: str

    # Nigerian Healthcare Defaults (can be in code as they're not sensitive)
    DEFAULT_COUNTRY: str = "Nigeria"
    SUPPORTED_LANGUAGES: List[str] = ["en", "ha", "yo", "ig"]

    class Config:
        case_sensitive = True

    def model_post_init(self, __context) -> None:
        """Validation after loading from environment"""
        # Validate that required values are present
        if not self.APP_NAME.strip():
            raise ValueError("APP_NAME cannot be empty")

        if not self.DATABASE_URL.strip():
            raise ValueError("DATABASE_URL cannot be empty")

        if not self.SECRET_KEY.strip():
            raise ValueError("SECRET_KEY cannot be empty")

        # Auto-enable LLM if API key is provided
        if self.LLM_API_KEY and self.LLM_API_KEY.strip() and not self.ENABLE_LLM:
            object.__setattr__(self, 'ENABLE_LLM', True)

        # Debug output (only in debug mode)
        if self.DEBUG:
            print("✅ All settings loaded from Docker environment:")
            print(f"   App: {self.APP_NAME} v{self.VERSION}")
            print(f"   Environment: {self.ENVIRONMENT}")
            print(f"   Host: {self.HOST}:{self.PORT}")
            print(
                f"   Database: {self.DATABASE_URL.split('@')[-1] if '@' in self.DATABASE_URL else 'configured'}")
            print(f"   LLM: {'Enabled' if self.ENABLE_LLM else 'Disabled'}")
            print(
                f"   Cache: {'Enabled' if self.ENABLE_CACHE else 'Disabled'}")


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
