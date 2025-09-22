# src/api/__init__.py
"""
Alanis Healthcare API Package
==============================
RESTful API for medical text processing and clinical insights.
Built with FastAPI for high performance and automatic documentation.
"""

from .main import app
from .dependencies import (
    get_text_cleaner,
    get_entity_extractor,
    get_classifier,
    get_medical_llm,
    get_medical_service
)
from .services.medical_service import MedicalService

# Define public API
__all__ = [
    "app",                    # FastAPI application instance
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

# API metadata for documentation
API_TITLE = "Alanis Healthcare NLP API"
API_DESCRIPTION = """
## Medical NLP API for Nigerian Healthcare

This API provides:
- **Text Processing**: Clean and normalize medical text
- **Entity Extraction**: Extract medications, conditions, symptoms
- **Clinical Classification**: Urgency triage and department routing
- **AI Insights**: LLM-powered diagnosis and treatment suggestions

### Optimized for Nigerian Healthcare:
- Recognizes local disease patterns (malaria, typhoid)
- Handles Nigerian medication names
- Considers resource constraints
- Supports offline operation for core features
"""

# API tags for endpoint grouping
API_TAGS = [
    {
        "name": "health",
        "description": "Health check endpoints"
    },
    {
        "name": "process",
        "description": "Medical text processing"
    },
    {
        "name": "extract",
        "description": "Entity extraction"
    },
    {
        "name": "classify",
        "description": "Clinical classification"
    },
    {
        "name": "ai",
        "description": "AI-powered insights"
    }
]
