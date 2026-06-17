"""
Clinical NLP Package
====================
Advanced NLP processing for clinical reports and medical documents.
Provides classification, triage, and AI-powered insights for Nigerian healthcare.
"""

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

__all__ = [
    "ClinicalClassifier",
    "ClinicalClassification",
    "UrgencyLevel",
    "Department",

    "MedicalLLM",
    "LLMResponse",
    "DiagnosisSuggestion",
    "TreatmentPlan"
]

__version__ = "1.0.0"

import logging
logger = logging.getLogger(__name__)
logger.debug(f"Clinical NLP package v{__version__} initialized")
