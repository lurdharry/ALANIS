# src/config/settings.py
"""
Configuration Schema for Alanis Healthcare System
==================================================
Defines configuration structure and types.
All values come from environment variables (docker-compose, k8s, etc.)
"""

from pydantic_settings import BaseSettings
from typing import Optional, List
from functools import lru_cache
from pathlib import Path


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

    # Nigerian Healthcare Defaults (can be in code as they're not sensitive)
    DEFAULT_COUNTRY: str = "Nigeria"
    SUPPORTED_LANGUAGES: List[str] = ["en", "ha", "yo", "ig"]

    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

# ============================================
# docker-compose.yml (Development)
# ============================================
"""
version: '3.8'

services:
  app:
    build: .
    ports:
      - "8000:8000"
    environment:
      # Application
      APP_NAME: "Alanis Healthcare NLP"
      VERSION: "1.0.0"
      ENVIRONMENT: development
      DEBUG: "true"
      
      # API
      API_PREFIX: "/api/v1"
      HOST: "0.0.0.0"
      PORT: "8000"
      WORKERS: "2"
      
      # Database
      DATABASE_URL: postgresql://postgres:postgres@db:5432/alanis_health
      
      # Cache
      REDIS_URL: redis://redis:6379
      
      # Security
      SECRET_KEY: dev-secret-key-change-in-production
      
      # LLM
      LLM_PROVIDER: openai
      LLM_MODEL: gpt-4
      LLM_API_KEY: ${LLM_API_KEY}  # From .env file
      
      # Features
      ENABLE_CACHE: "true"
      ENABLE_LLM: "true"
      
    depends_on:
      - db
      - redis
    volumes:
      - ./src:/app/src
      - ./data:/app/data

  db:
    image: postgres:15-alpine
    environment:
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: postgres
      POSTGRES_DB: alanis_health
    volumes:
      - postgres_data:/var/lib/postgresql/data

  redis:
    image: redis:7-alpine
    volumes:
      - redis_data:/data

volumes:
  postgres_data:
  redis_data:
"""

# ============================================
# docker-compose.prod.yml (Production)
# ============================================
"""
version: '3.8'

services:
  app:
    image: alanis-healthcare:latest
    ports:
      - "80:8000"
    environment:
      # Application
      APP_NAME: "Alanis Healthcare NLP"
      VERSION: "${VERSION}"
      ENVIRONMENT: production
      DEBUG: "false"
      
      # API
      API_PREFIX: "/api/v1"
      HOST: "0.0.0.0"
      PORT: "8000"
      WORKERS: "4"
      
      # Database (from secrets)
      DATABASE_URL: ${DATABASE_URL}
      
      # Cache
      REDIS_URL: ${REDIS_URL}
      
      # Security (from secrets)
      SECRET_KEY: ${SECRET_KEY}
      
      # LLM (from secrets)
      LLM_PROVIDER: ${LLM_PROVIDER}
      LLM_MODEL: ${LLM_MODEL}
      LLM_API_KEY: ${LLM_API_KEY}
      
      # Features
      ENABLE_CACHE: "true"
      ENABLE_LLM: "true"
      
    deploy:
      replicas: 3
      resources:
        limits:
          cpus: '2'
          memory: 2G
        reservations:
          cpus: '1'
          memory: 1G
      
  db:
    image: postgres:15-alpine
    environment:
      POSTGRES_USER: ${DB_USER}
      POSTGRES_PASSWORD: ${DB_PASSWORD}
      POSTGRES_DB: ${DB_NAME}
    volumes:
      - postgres_data:/var/lib/postgresql/data
    deploy:
      resources:
        limits:
          cpus: '2'
          memory: 4G

  redis:
    image: redis:7-alpine
    command: redis-server --requirepass ${REDIS_PASSWORD}
    volumes:
      - redis_data:/data
    deploy:
      resources:
        limits:
          cpus: '1'
          memory: 1G

  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf
      - ./ssl:/etc/nginx/ssl
    depends_on:
      - app

volumes:
  postgres_data:
  redis_data:
"""

# ============================================
# .env (Local development only - gitignored)
# ============================================
"""
# .env - Local development only
LLM_API_KEY=sk-your-dev-key-here
"""

# ============================================
# .env.production (Production - managed by CI/CD)
# ============================================
"""
# .env.production - Managed by DevOps/CI/CD
VERSION=1.0.0
DATABASE_URL=postgresql://prod_user:${DB_PASSWORD}@prod-db.aws.com:5432/alanis
REDIS_URL=redis://:${REDIS_PASSWORD}@prod-redis.aws.com:6379
SECRET_KEY=${GENERATED_SECRET_KEY}
LLM_API_KEY=${OPENAI_PROD_KEY}
LLM_PROVIDER=azure
LLM_MODEL=gpt-4
DB_USER=alanis_prod
DB_PASSWORD=${SECURE_DB_PASSWORD}
DB_NAME=alanis_production
REDIS_PASSWORD=${SECURE_REDIS_PASSWORD}
"""
