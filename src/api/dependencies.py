# src/api/dependencies.py
"""
Dependency Injection for FastAPI
=================================
Provides dependency functions for clean separation of concerns.
Manages instances of services and handles their lifecycle.
"""

from functools import lru_cache
from typing import Optional
import logging

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from config.settings import settings
from preprocessing.medical_text_cleaner import MedicalTextCleaner
from entity_extraction.medical_entity_extractor import MedicalEntityExtractor
from clinical_nlp.medical_report.clinical_classifier import ClinicalClassifier
from clinical_nlp.llm.medical_llm import MedicalLLM
from .services.medical_service import MedicalService

logger = logging.getLogger(__name__)

# Security scheme for API authentication (optional)
security = HTTPBearer(auto_error=False)


# ============================================
# SINGLETON INSTANCES (Created Once)
# ============================================

@lru_cache()
def get_text_cleaner() -> MedicalTextCleaner:
    """
    Get text cleaner instance (singleton).
    Cached to avoid recreating for each request.
    """
    logger.debug("Creating MedicalTextCleaner instance")
    return MedicalTextCleaner()


@lru_cache()
def get_entity_extractor() -> MedicalEntityExtractor:
    """
    Get entity extractor instance (singleton).
    Heavy initialization, so we cache it.
    """
    logger.debug("Creating MedicalEntityExtractor instance")
    return MedicalEntityExtractor()


@lru_cache()
def get_classifier() -> ClinicalClassifier:
    """
    Get clinical classifier instance (singleton).
    Rules are loaded once and reused.
    """
    logger.debug("Creating ClinicalClassifier instance")
    return ClinicalClassifier()


@lru_cache()
def get_medical_llm() -> Optional[MedicalLLM]:
    """
    Get medical LLM instance (singleton).
    Returns None if LLM is disabled or not configured.
    """
    if not settings.ENABLE_LLM:
        logger.warning("LLM is disabled in settings")
        return None

    if not settings.LLM_API_KEY:
        logger.warning("LLM API key not configured")
        return None

    logger.debug("Creating MedicalLLM instance")
    return MedicalLLM()


# ============================================
# SERVICE LAYER (Main Business Logic)
# ============================================

def get_medical_service(
    text_cleaner: MedicalTextCleaner = Depends(get_text_cleaner),
    entity_extractor: MedicalEntityExtractor = Depends(get_entity_extractor),
    classifier: ClinicalClassifier = Depends(get_classifier),
    llm: Optional[MedicalLLM] = Depends(get_medical_llm)
) -> MedicalService:
    """
    Get medical service with all dependencies injected.
    This is the main service that orchestrates all components.
    """
    return MedicalService(
        text_cleaner=text_cleaner,
        entity_extractor=entity_extractor,
        classifier=classifier,
        medical_llm=llm
    )


# ============================================
# AUTHENTICATION (Optional)
# ============================================

async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
) -> Optional[dict]:
    """
    Simple bearer token authentication (optional).
    In production, validate token against database or JWT.
    """
    # If authentication is not required, return None
    if not settings.get("REQUIRE_AUTH", False):
        return None

    # Check if credentials provided
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Validate token (simplified - in production, check against database)
    token = credentials.credentials
    if token != settings.get("API_TOKEN", ""):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Return user info (in production, fetch from database)
    return {"user_id": "authenticated_user"}


# ============================================
# REQUEST VALIDATION
# ============================================

def validate_text_input(text: str) -> str:
    """
    Validate text input for API endpoints.
    Raises HTTPException if invalid.
    """
    # Check if text is empty
    if not text or not text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text input cannot be empty"
        )

    # Check text length
    if len(text) > 50000:  # ~10 pages
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text too long (max 50,000 characters)"
        )

    # Check for minimum medical content
    if len(text) < 10:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text too short (min 10 characters)"
        )

    return text.strip()


def validate_patient_age(age: Optional[int]) -> Optional[int]:
    """
    Validate patient age if provided.
    """
    if age is None:
        return None

    if age < 0 or age > 150:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid age (must be 0-150)"
        )

    return age


# ============================================
# CACHE MANAGEMENT
# ============================================

def clear_caches():
    """
    Clear all cached instances.
    Useful for testing or when configuration changes.
    """
    get_text_cleaner.cache_clear()
    get_entity_extractor.cache_clear()
    get_classifier.cache_clear()
    get_medical_llm.cache_clear()
    logger.info("All dependency caches cleared")


# ============================================
# HEALTH CHECKS
# ============================================

def check_dependencies_health() -> dict:
    """
    Check health of all dependencies.
    Used by health check endpoints.
    """
    health = {
        "text_cleaner": "healthy",
        "entity_extractor": "healthy",
        "classifier": "healthy",
        "medical_llm": "not configured",
        "database": "not configured"
    }

    try:
        # Check if components can be instantiated
        _ = get_text_cleaner()
        _ = get_entity_extractor()
        _ = get_classifier()

        # Check LLM if enabled
        if settings.ENABLE_LLM:
            llm = get_medical_llm()
            if llm:
                health["medical_llm"] = "healthy"
            else:
                health["medical_llm"] = "configuration error"

    except Exception as e:
        logger.error(f"Dependency health check failed: {e}")
        health["error"] = str(e)

    return health


# ============================================
# RATE LIMITING (Optional)
# ============================================

class RateLimiter:
    """
    Simple in-memory rate limiter.
    In production, use Redis for distributed rate limiting.
    """

    def __init__(self):
        self.requests = {}  # Track requests per IP

    async def check_rate_limit(self, client_ip: str) -> bool:
        """
        Check if client has exceeded rate limit.

        Returns:
            True if within limit, False if exceeded
        """
        # Simplified implementation
        # In production, use Redis with sliding window

        if not settings.RATE_LIMIT_ENABLED:
            return True

        # Get request count for this IP
        count = self.requests.get(client_ip, 0)

        if count >= settings.RATE_LIMIT_PER_MINUTE:
            return False

        # Increment counter
        self.requests[client_ip] = count + 1

        return True


# Create rate limiter instance
rate_limiter = RateLimiter()


async def check_rate_limit(client_ip: str):
    """
    Dependency to check rate limiting.
    Raises HTTPException if limit exceeded.
    """
    if not await rate_limiter.check_rate_limit(client_ip):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please try again later."
        )
