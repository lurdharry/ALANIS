# src/clinical_nlp/__init__.py
"""
Clinical NLP Package
====================
Advanced NLP processing for clinical reports and medical documents.
Provides classification, triage, and AI-powered insights for Nigerian healthcare.
"""

# Import from submodules
from .medical_report.clinical_classifier import (
    ClinicalClassifier,
    ClinicalClassification,
    UrgencyLevel,
    Department
)

from .llm.medical_llm import (
    MedicalLLM,
    LLMResponse,
    DiagnosisSuggestion,
    TreatmentPlan
)

# Define public API
__all__ = [
    # Classification components
    "ClinicalClassifier",
    "ClinicalClassification",
    "UrgencyLevel",
    "Department",

    # LLM components
    "MedicalLLM",
    "LLMResponse",
    "DiagnosisSuggestion",
    "TreatmentPlan"
]

# Package version
__version__ = "1.0.0"

# Package-level logging
import logging
logger = logging.getLogger(__name__)
logger.debug(f"Clinical NLP package v{__version__} initialized")
