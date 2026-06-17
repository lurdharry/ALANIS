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

__all__ = [
    "MedicalEntityExtractor",
    "MedicalEntity",
    "EntityType",
    "EntityRelation",
    "ExtractionResult"
]
