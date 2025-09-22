# src/entity_extraction/__init__.py
"""
Medical Entity Extraction Package
==================================
Extracts medical entities (medications, conditions, symptoms, etc.)
from Nigerian healthcare text.
"""

from .medical_entity_extractor import (
    MedicalEntityExtractor,
    MedicalEntity,
    EntityType,
    EntityRelation,
    ExtractionResult
)

# Define public API - export all classes that users need
__all__ = [
    "MedicalEntityExtractor",  # Main extractor class
    "MedicalEntity",           # Entity data class
    "EntityType",              # Entity type enum
    "EntityRelation",          # Relationships between entities
    "ExtractionResult"         # Complete extraction results
]
