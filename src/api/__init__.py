# src/api/__init__.py
"""
Alanis Healthcare API Package
==============================
RESTful API for medical text processing and clinical insights.
Built with FastAPI for high performance and automatic documentation.
"""


from .dependencies import (
    get_text_cleaner,
    get_entity_extractor,
    get_classifier,
    get_medical_llm,
    get_medical_service
)
from .services.medical_service import MedicalService

# Define public API
__all__ = [                 # FastAPI application instance
    "MedicalService",         # Main service class

    # Dependency injection functions
    "get_text_cleaner",
    "get_entity_extractor",
    "get_classifier",
    "get_medical_llm",
    "get_medical_service"
]

# Package version
__version__ = "1.0.0"
