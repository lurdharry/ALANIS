
"""
Medical LLM Integration Module
===============================
Provides AI-powered medical insights using Large Language Models.
Supports multiple LLM providers for Nigerian healthcare context.
"""

from .medical_llm import (
    MedicalLLM,
    LLMResponse,
    DiagnosisSuggestion,
    TreatmentPlan
)

__all__ = [
    "MedicalLLM",
    "LLMResponse",
    "DiagnosisSuggestion",
    "TreatmentPlan"
]
