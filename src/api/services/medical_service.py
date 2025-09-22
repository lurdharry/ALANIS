"""
Medical Service - Business Logic Orchestration
===============================================
Orchestrates all NLP components to process medical text.
This is where entity extraction, classification, and LLM work together.
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
import logging
from datetime import datetime

from preprocessing.medical_text_cleaner import MedicalTextCleaner
from entity_extraction.medical_entity_extractor import MedicalEntityExtractor, EntityType
from clinical_nlp.medical_report.clinical_classifier import ClinicalClassifier, UrgencyLevel
from clinical_nlp.llm.medical_llm import MedicalLLM

logger = logging.getLogger(__name__)


# ============================================
# DATA CLASSES
# ============================================

@dataclass
class ProcessingResult:
    """Complete result from processing medical text"""

    # Original input
    original_text: str
    cleaned_text: str

    # Extracted data
    entities: List[Dict]
    entity_relations: List[Dict]
    sections: Dict[str, str]

    # Classification
    urgency: str
    department: str
    risk_factors: List[str]
    red_flags: List[str]

    # AI insights (optional)
    ai_diagnosis: Optional[Dict] = None
    ai_treatment: Optional[Dict] = None
    summary: Optional[str] = None

    # Metadata
    processing_time_ms: float = 0.0
    confidence_score: float = 0.0
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON response"""
        return {
            'original_text': self.original_text,
            'cleaned_text': self.cleaned_text,
            'entities': self.entities,
            'entity_relations': self.entity_relations,
            'sections': self.sections,
            'classification': {
                'urgency': self.urgency,
                'department': self.department,
                'risk_factors': self.risk_factors,
                'red_flags': self.red_flags
            },
            'ai_insights': {
                'diagnosis': self.ai_diagnosis,
                'treatment': self.ai_treatment,
                'summary': self.summary
            },
            'metadata': {
                'processing_time_ms': self.processing_time_ms,
                'confidence_score': self.confidence_score,
                'warnings': self.warnings
            }
        }


# ============================================
# MAIN SERVICE CLASS
# ============================================

class MedicalService:
    """
    Main service that orchestrates all NLP components.
    This is where the magic happens - combining extraction, classification, and AI.
    """

    def __init__(self,
                 text_cleaner: MedicalTextCleaner,
                 entity_extractor: MedicalEntityExtractor,
                 classifier: ClinicalClassifier,
                 medical_llm: Optional[MedicalLLM] = None):
        """
        Initialize with all required components.

        Args:
            text_cleaner: Text preprocessing component
            entity_extractor: Entity extraction component
            classifier: Clinical classification component
            medical_llm: Optional LLM for AI insights
        """
        self.text_cleaner = text_cleaner
        self.entity_extractor = entity_extractor
        self.classifier = classifier
        self.medical_llm = medical_llm

        logger.info(
            f"MedicalService initialized (LLM: {'enabled' if medical_llm else 'disabled'})")

    # ============================================
    # MAIN PROCESSING METHOD
    # ============================================

    def process_clinical_text(self,
                              text: str,
                              enable_ai: bool = True,
                              extract_sections: bool = True) -> ProcessingResult:
        """
        Process medical text through the full pipeline.

        Args:
            text: Raw medical text
            enable_ai: Use AI for insights (if available)
            extract_sections: Extract document sections

        Returns:
            ProcessingResult with all extracted information
        """

        start_time = datetime.now()
        warnings = []

        try:
            # STEP 1: Clean and normalize text
            logger.debug("Step 1: Cleaning text")
            cleaned_text = self.text_cleaner.clean(text)

            # STEP 2: Extract document sections
            sections = {}
            if extract_sections:
                logger.debug("Step 2: Extracting sections")
                sections = self.text_cleaner.extract_sections(text)

            # STEP 3: Extract medical entities
            logger.debug("Step 3: Extracting entities")
            extraction_result = self.entity_extractor.extract_all(cleaned_text)

            # Convert entities to dict format
            entities = [
                {
                    'text': e.text,
                    'type': e.type.value,
                    'start': e.start_pos,
                    'end': e.end_pos,
                    'confidence': e.confidence,
                    'normalized': e.normalized,
                    'attributes': e.attributes
                }
                for e in extraction_result.entities
            ]

            # Convert relations to dict format
            relations = [
                {
                    'entity1': r.entity1.text,
                    'entity2': r.entity2.text,
                    'relation': r.relation_type,
                    'confidence': r.confidence
                }
                for r in extraction_result.relations
            ]

            # STEP 4: Classify urgency and department
            logger.debug("Step 4: Classifying clinical urgency")
            classification = self.classifier.classify(cleaned_text)

            # STEP 5: AI insights (optional)
            ai_diagnosis = None
            ai_treatment = None
            summary = None

            if enable_ai and self.medical_llm:
                logger.debug("Step 5: Generating AI insights")

                # Only use AI for complex or urgent cases
                if self._should_use_ai(classification.urgency, len(entities)):
                    # Extract relevant information for AI
                    symptoms = [e for e in extraction_result.entities
                                if e.type == EntityType.SYMPTOM]
                    conditions = [e for e in extraction_result.entities
                                  if e.type == EntityType.CONDITION]

                    # Get AI diagnosis suggestion
                    if symptoms:
                        try:
                            diagnosis_suggestion = self.medical_llm.suggest_diagnosis(
                                symptoms=[s.text for s in symptoms]
                            )
                            ai_diagnosis = diagnosis_suggestion.to_dict()
                        except Exception as e:
                            logger.error(f"AI diagnosis failed: {e}")
                            warnings.append("AI diagnosis unavailable")

                    # Get AI treatment plan
                    if conditions:
                        try:
                            treatment_plan = self.medical_llm.generate_treatment_plan(
                                diagnosis=conditions[0].text
                            )
                            ai_treatment = treatment_plan.to_dict()
                        except Exception as e:
                            logger.error(f"AI treatment failed: {e}")
                            warnings.append("AI treatment plan unavailable")

                    # Generate summary
                    try:
                        summary = self.medical_llm.summarize_clinical_note(
                            cleaned_text)
                    except Exception as e:
                        logger.error(f"AI summary failed: {e}")
                        warnings.append("AI summary unavailable")

            # Calculate processing time
            processing_time = (
                datetime.now() - start_time).total_seconds() * 1000

            # Create result
            result = ProcessingResult(
                original_text=text,
                cleaned_text=cleaned_text,
                entities=entities,
                entity_relations=relations,
                sections=sections,
                urgency=classification.urgency.value,
                department=classification.department.value,
                risk_factors=classification.risk_factors,
                red_flags=classification.red_flags,
                ai_diagnosis=ai_diagnosis,
                ai_treatment=ai_treatment,
                summary=summary,
                processing_time_ms=processing_time,
                confidence_score=classification.confidence,
                warnings=warnings
            )

            logger.info(f"Processed text in {processing_time:.2f}ms")
            return result

        except Exception as e:
            logger.error(f"Processing failed: {e}")
            raise

    # ============================================
    # SPECIALIZED METHODS
    # ============================================

    def extract_entities_only(self, text: str) -> Dict:
        """
        Extract only entities without full processing.
        Faster when you just need entity extraction.
        """
        cleaned_text = self.text_cleaner.clean(text)
        extraction_result = self.entity_extractor.extract_all(cleaned_text)

        return {
            'entities': [e.to_dict() for e in extraction_result.entities],
            'relations': [
                {
                    'entity1': r.entity1.text,
                    'entity2': r.entity2.text,
                    'relation': r.relation_type
                }
                for r in extraction_result.relations
            ]
        }

    def classify_urgency_only(self, text: str) -> Dict:
        """
        Classify urgency without full processing.
        Useful for quick triage.
        """
        cleaned_text = self.text_cleaner.clean(text)
        classification = self.classifier.classify(cleaned_text)

        return {
            'urgency': classification.urgency.value,
            'time_to_treatment': classification.urgency.time_to_treatment(),
            'department': classification.department.value,
            'confidence': classification.confidence,
            'red_flags': classification.red_flags
        }

    def get_ai_diagnosis(self, text: str) -> Optional[Dict]:
        """
        Get AI diagnosis suggestion directly.
        Skips entity extraction if not needed.
        """
        if not self.medical_llm:
            return None

        # Extract symptoms quickly
        cleaned_text = self.text_cleaner.clean(text)
        extraction_result = self.entity_extractor.extract_all(cleaned_text)

        symptoms = [e.text for e in extraction_result.entities
                    if e.type == EntityType.SYMPTOM]

        if not symptoms:
            return {"error": "No symptoms found in text"}

        try:
            diagnosis = self.medical_llm.suggest_diagnosis(symptoms=symptoms)
            return diagnosis.to_dict()
        except Exception as e:
            logger.error(f"AI diagnosis failed: {e}")
            return {"error": str(e)}

    def generate_patient_summary(self, text: str) -> str:
        """
        Generate patient-friendly summary.
        Uses simple language for patient education.
        """
        if not self.medical_llm:
            return "Summary generation requires AI service"

        # Process text first
        result = self.process_clinical_text(text, enable_ai=False)

        # Create structured summary
        summary_parts = []

        # Main complaint
        if result.sections.get('chief_complaint'):
            summary_parts.append(
                f"Main concern: {result.sections['chief_complaint']}")

        # Identified conditions
        conditions = [e for e in result.entities if e['type'] == 'condition']
        if conditions:
            summary_parts.append(
                f"Conditions found: {', '.join(c['text'] for c in conditions)}")

        # Medications
        medications = [e for e in result.entities if e['type'] == 'medication']
        if medications:
            summary_parts.append(
                f"Medications: {', '.join(m['text'] for m in medications)}")

        # Urgency
        summary_parts.append(f"Urgency: {result.urgency}")

        return "\n".join(summary_parts)

    # ============================================
    # UTILITY METHODS
    # ============================================

    def _should_use_ai(self, urgency: UrgencyLevel, entity_count: int) -> bool:
        """
        Determine if AI should be used based on case complexity.
        Helps manage API costs by using AI selectively.
        """
        # Use AI for critical/urgent cases
        if urgency in [UrgencyLevel.CRITICAL, UrgencyLevel.URGENT]:
            return True

        # Use AI for complex cases (many entities)
        if entity_count > 10:
            return True

        # Skip AI for simple routine cases
        return False

    def validate_input(self, text: str) -> List[str]:
        """
        Validate input text and return any warnings.
        """
        warnings = []

        if len(text) < 20:
            warnings.append("Text very short - results may be limited")

        if len(text) > 10000:
            warnings.append("Text very long - processing may be slow")

        # Check for medical content
        medical_keywords = ['patient', 'symptom',
                            'diagnosis', 'treatment', 'medication']
        if not any(keyword in text.lower() for keyword in medical_keywords):
            warnings.append("Text may not contain medical content")

        return warnings

    def get_statistics(self, text: str) -> Dict:
        """
        Get statistics about the processed text.
        """
        result = self.process_clinical_text(text, enable_ai=False)

        return {
            'text_length': len(text),
            'cleaned_length': len(result.cleaned_text),
            'entity_count': len(result.entities),
            'relation_count': len(result.entity_relations),
            'section_count': len(result.sections),
            'entity_types': self._count_entity_types(result.entities),
            'has_critical_findings': result.urgency in ['critical', 'urgent'],
            'red_flag_count': len(result.red_flags),
            'risk_factor_count': len(result.risk_factors)
        }

    def _count_entity_types(self, entities: List[Dict]) -> Dict[str, int]:
        """Count entities by type"""
        counts = {}
        for entity in entities:
            entity_type = entity['type']
            counts[entity_type] = counts.get(entity_type, 0) + 1
        return counts
