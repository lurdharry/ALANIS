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

__all__ = [
    "MedicalService",

    "get_text_cleaner",
    "get_entity_extractor",
    "get_classifier",
    "get_medical_llm",
    "get_medical_service"
]

__version__ = "1.0.0"
