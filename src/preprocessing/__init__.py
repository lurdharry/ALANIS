"""
Medical Text Preprocessing Package
===================================
Handles cleaning, normalization, and preparation of medical text data
for NLP processing in the Nigerian healthcare context.
"""

import logging
from .medical_text_cleaner import (
    MedicalTextCleaner,
    TextSection,
    CleaningOptions,
    TextStatistics
)

# Define what's available when someone imports from preprocessing
__all__ = [
    "MedicalTextCleaner",   # Main cleaning class
    "TextSection",          # Data class for text sections
    "CleaningOptions",      # Configuration for cleaning process
    "TextStatistics",       # Statistics about cleaned text
    "clean_medical_text",   # Convenience function
    "extract_sections",     # Convenience function
]

# Package version
__version__ = "1.0.0"

# ============================================
# CONVENIENCE FUNCTIONS
# ============================================


def clean_medical_text(
    text: str,
    expand_abbreviations: bool = True,
    normalize_nigerian_terms: bool = True,
    remove_phi: bool = True
) -> str:
    """
    Quick function to clean medical text without instantiating a class

    Args:
        text: Raw medical text to clean
        expand_abbreviations: Convert medical abbreviations to full forms
        normalize_nigerian_terms: Standardize local Nigerian medical terms
        remove_phi: Remove potential Personal Health Information

    Returns:
        Cleaned medical text

    Example:
        >>> from preprocessing import clean_medical_text
        >>> clean_text = clean_medical_text("Pt c/o headache x 3 days")
        >>> print(clean_text)
        "patient complains of headache for 3 days"
    """
    cleaner = MedicalTextCleaner()
    return cleaner.clean(
        text,
        expand_abbreviations=expand_abbreviations,
        normalize_nigerian_terms=normalize_nigerian_terms,
        remove_phi=remove_phi
    )


def extract_sections(text: str) -> dict:
    """
    Extract standard medical document sections from text

    Args:
        text: Medical document text

    Returns:
        Dictionary mapping section names to content

    Example:
        >>> from preprocessing import extract_sections
        >>> sections = extract_sections(medical_report_text)
        >>> print(sections.keys())
        ['chief_complaint', 'history', 'examination', 'diagnosis', 'plan']
    """
    cleaner = MedicalTextCleaner()
    return cleaner.extract_sections(text)


# ============================================
# PACKAGE INITIALIZATION
# ============================================

# Log package import for debugging
logger = logging.getLogger(__name__)
logger.debug(f"Preprocessing package v{__version__} initialized")
