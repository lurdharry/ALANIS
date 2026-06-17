"""
Medical Report Analysis Module
===============================
Analyzes and classifies clinical reports for triage and routing.
"""

from .clinical_classifier import (
    ClinicalClassifier,
    ClinicalClassification,
    UrgencyLevel,
    Department
)

__all__ = [
    "ClinicalClassifier",
    "ClinicalClassification",
    "UrgencyLevel",
    "Department"
]
