"""
Orchestrates all NLP components to process medical text.
This is where entity extraction, classification, and LLM work together.
"""

import hashlib
import logging
from datetime import datetime

from dataclasses import dataclass, field
from typing import Dict, List, Optional


# Fixed imports with proper src prefix
from src.preprocessing.medical_text_cleaner import MedicalTextCleaner
from src.entity_extraction.medical_entity_extractor import MedicalEntityExtractor
from src.clinical_nlp.medical_report.clinical_classifier import ClinicalClassifier
from src.clinical_nlp.llm.medical_llm import MedicalLLM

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
    entities: Dict[str, List]  # Changed to match actual output format
    sections: Dict[str, str]

    # Classification
    urgency: Optional[str] = None
    department: Optional[str] = None
    risk_factors: List[str] = field(default_factory=list)
    red_flags: List[str] = field(default_factory=list)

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
            'sections': self.sections,
            'classification': {
                'urgency': self.urgency,
                'department': self.department,
                'risk_factors': self.risk_factors,
                'red_flags': self.red_flags,
                'confidence': self.confidence_score
            },
            'ai_insights': {
                'diagnosis': self.ai_diagnosis,
                'treatment': self.ai_treatment,
                'summary': self.summary
            } if (self.ai_diagnosis or self.ai_treatment or self.summary) else None,
            'metadata': {
                'processing_time_ms': self.processing_time_ms,
                'warnings': self.warnings
            }
        }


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
        self._cache = {}

        logger.info(
            "MedicalService initialized (LLM: {'enabled' if %s else 'disabled'})", medical_llm)

    # ============================================
    # MAIN PROCESSING METHOD
    # ============================================

    def process_clinical_text(self,
                              text: str,
                              enable_ai: bool = False,
                              extract_sections: bool = True) -> Dict:
        """
        Process medical text through the full pipeline.
        Returns a dictionary for easy JSON serialization.
        """
        cache_key = hashlib.md5(
            f"{text}:{enable_ai}:{extract_sections}".encode()).hexdigest()

        if cache_key in self._cache:
            logger.debug("Returning cached result")
            cached = self._cache[cache_key].copy()
            cached['from_cache'] = True
            return cached

        start_time = datetime.now()
        warnings = []

        try:

            logger.debug("Step 1: Cleaning text")
            cleaned_text = self.text_cleaner.clean(text)

            sections = {}
            if extract_sections:
                logger.debug("Step 2: Extracting sections")
                try:
                    sections = self.text_cleaner.extract_sections(text)
                except Exception as e:
                    logger.warning("Section extraction failed: %s", e)
                    sections = {}

            logger.debug("Step 3: Extracting entities")
            entities_result = self.entity_extractor.extract(cleaned_text)

            entities = entities_result.get('entities', {})

            logger.debug("Step 4: Classifying clinical urgency")
            classification = None
            urgency = None
            department = None
            risk_factors = []
            red_flags = []
            confidence = 0.0

            try:
                classification = self.classifier.classify(
                    cleaned_text)
                urgency = classification.get('urgency', 'ROUTINE')
                department = classification.get('department', 'GENERAL')
                risk_factors = classification.get('risk_factors', [])
                red_flags = classification.get('red_flags', [])
                confidence = classification.get('confidence', 0.5)
            except Exception as e:
                logger.warning("Classification failed: %s", e)
                urgency = 'ROUTINE'
                department = 'GENERAL'

            ai_diagnosis = None
            ai_treatment = None
            summary = None

            if enable_ai and self.medical_llm:
                logger.debug("Step 5: Generating AI insights")

                # Only use AI for complex or urgent cases
                if self._should_use_ai(urgency, len(entities.get('symptoms', []))):
                    symptoms = entities.get('symptoms', [])
                    conditions = entities.get('conditions', [])

                    if symptoms:
                        try:
                            ai_diagnosis = self.medical_llm.suggest_diagnosis(
                                symptoms=[s['text'] if isinstance(
                                    s, dict) else s for s in symptoms]
                            )
                            if hasattr(ai_diagnosis, 'to_dict'):
                                ai_diagnosis = ai_diagnosis.to_dict()
                        except Exception as e:
                            logger.error("AI diagnosis failed: %s", e)
                            warnings.append("AI diagnosis unavailable")

                    if conditions:
                        try:
                            condition_text = conditions[0]['text'] if isinstance(
                                conditions[0], dict) else conditions[0]
                            ai_treatment = self.medical_llm.generate_treatment_plan(
                                diagnosis=condition_text
                            )
                            if hasattr(ai_treatment, 'to_dict'):
                                ai_treatment = ai_treatment.to_dict()
                        except Exception as e:
                            logger.error("AI treatment failed: %s", e)
                            warnings.append("AI treatment plan unavailable")

                    try:
                        summary = self.medical_llm.summarize_clinical_note(
                            cleaned_text)
                    except Exception as e:
                        logger.error("AI summary failed: %s", e)
                        warnings.append("AI summary unavailable")

            processing_time = (
                datetime.now() - start_time).total_seconds() * 1000

            result = {
                'original_text': text,
                'cleaned_text': cleaned_text,
                'entities': entities,
                'sections': sections,
                'urgency': urgency,
                'department': department,
                'risk_factors': risk_factors,
                'red_flags': red_flags,
                'confidence_score': confidence,
                'processing_time_ms': processing_time,
                'warnings': warnings
            }

            if ai_diagnosis or ai_treatment or summary:
                result['ai_insights'] = {
                    'diagnosis': ai_diagnosis,
                    'treatment': ai_treatment,
                    'summary': summary
                }

            logger.info("Processed text in %.2fms", processing_time)

            self._cache[cache_key] = result

            if len(self._cache) > 100:
                self._cache.clear()
            return result

        except Exception as e:
            logger.error("Processing failed: %s", e)
            raise

    def extract_entities_only(self, text: str) -> Dict:
        """Extract only entities without full processing."""
        cleaned_text = self.text_cleaner.clean(text)
        return self.entity_extractor.extract(cleaned_text)

    def classify_urgency_only(self, text: str) -> Dict:
        """Classify urgency without full processing."""
        cleaned_text = self.text_cleaner.clean(text)
        entities = self.entity_extractor.extract(cleaned_text)
        return self.classifier.classify(cleaned_text)

    def get_ai_diagnosis(self, text: str) -> Optional[Dict]:
        """Get AI diagnosis suggestion directly."""
        if not self.medical_llm:
            return {"error": "AI service not configured"}

        # Extract symptoms quickly
        cleaned_text = self.text_cleaner.clean(text)
        entities = self.entity_extractor.extract(cleaned_text)
        symptoms = entities.get('entities', {}).get('symptoms', [])

        if not symptoms:
            return {"error": "No symptoms found in text"}

        try:
            symptom_texts = [s['text'] if isinstance(
                s, dict) else s for s in symptoms]
            diagnosis = self.medical_llm.suggest_diagnosis(
                symptoms=symptom_texts)
            return diagnosis.to_dict() if hasattr(diagnosis, 'to_dict') else diagnosis
        except Exception as e:
            logger.error("AI diagnosis failed: %s", e)
            return {"error": str(e)}

    def recommend_medications(self,
                              condition: str,
                              allergies: List[str] = None,
                              current_meds: List[str] = None,
                              age: Optional[int] = None) -> List[Dict]:
        """
        Recommend medications for a condition.
        Nigerian context-aware recommendations.
        """
        # Basic medication recommendations (can be enhanced with database)
        medication_map = {
            'malaria': [
                {'name': 'Artemether-lumefantrine',
                    'dosage': '80mg/480mg BD x 3 days', 'local_brand': 'Coartem'},
                {'name': 'Artesunate', 'dosage': '2.4mg/kg IV', 'for': 'severe cases'}
            ],
            'typhoid': [
                {'name': 'Ciprofloxacin', 'dosage': '500mg BD x 7 days'},
                {'name': 'Azithromycin',
                    'dosage': '1g daily x 5 days', 'alternative': True}
            ],
            'hypertension': [
                {'name': 'Amlodipine', 'dosage': '5mg daily', 'first_line': True},
                {'name': 'Lisinopril', 'dosage': '10mg daily'},
                {'name': 'Hydrochlorothiazide', 'dosage': '25mg daily'}
            ],
            'diabetes': [
                {'name': 'Metformin', 'dosage': '500mg BD', 'first_line': True},
                {'name': 'Glibenclamide', 'dosage': '5mg daily'}
            ]
        }

        # Get base recommendations
        condition_lower = condition.lower()
        recommendations = []

        for key, meds in medication_map.items():
            if key in condition_lower:
                recommendations.extend(meds)

        # Filter based on allergies
        if allergies and recommendations:
            recommendations = [
                med for med in recommendations
                if not any(allergy.lower() in med['name'].lower() for allergy in allergies)
            ]

        # Consider age adjustments
        if age and age < 12:
            for med in recommendations:
                med['pediatric_note'] = 'Adjust dosage for pediatric patient'
        elif age and age > 65:
            for med in recommendations:
                med['geriatric_note'] = 'Consider reduced dosage for elderly patient'

        return recommendations if recommendations else [
            {'message': f'No specific recommendations found for {condition}'}
        ]

    def generate_patient_summary(self, text: str) -> str:
        """Generate patient-friendly summary."""
        result = self.process_clinical_text(text, enable_ai=False)

        summary_parts = []

        # Main complaints
        symptoms = result.get('entities', {}).get('symptoms', [])
        if symptoms:
            symptom_list = [s['text'] if isinstance(
                s, dict) else s for s in symptoms[:3]]
            summary_parts.append(f"Symptoms: {', '.join(symptom_list)}")

        # Identified conditions
        conditions = result.get('entities', {}).get('conditions', [])
        if conditions:
            condition_list = [c['text'] if isinstance(
                c, dict) else c for c in conditions]
            summary_parts.append(
                f"Conditions found: {', '.join(condition_list)}")

        # Medications
        medications = result.get('entities', {}).get('medications', [])
        if medications:
            med_list = [m['text'] if isinstance(
                m, dict) else m for m in medications[:3]]
            summary_parts.append(f"Medications: {', '.join(med_list)}")

        # Urgency
        urgency = result.get('urgency', 'ROUTINE')
        if urgency in ['EMERGENCY', 'URGENT']:
            summary_parts.append(
                "⚠️ URGENCY: %s - Seek immediate medical attention", urgency)
        else:
            summary_parts.append(f"Urgency level: {urgency}")

        # Department
        department = result.get('department', 'GENERAL')
        summary_parts.append(f"Recommended department: {department}")

        return "\n".join(summary_parts)

    # ============================================
    # UTILITY METHODS
    # ============================================

    def _should_use_ai(self, urgency: str, entity_count: int) -> bool:
        """Determine if AI should be used based on case complexity."""

        if urgency in ['EMERGENCY', 'URGENT', 'HIGH']:
            return True

        # Use AI for complex cases (many entities)
        if entity_count > 3:
            return True

        return False

    def validate_input(self, text: str) -> List[str]:
        """Validate input text and return any warnings."""
        warnings = []

        if len(text) < 20:
            warnings.append("Text very short - results may be limited")

        if len(text) > 10000:
            warnings.append("Text very long - processing may be slow")

        # Check for medical content
        medical_keywords = ['patient', 'symptom', 'diagnosis', 'treatment', 'medication',
                            'fever', 'pain', 'malaria', 'typhoid']
        if not any(keyword in text.lower() for keyword in medical_keywords):
            warnings.append("Text may not contain medical content")

        return warnings

    def get_statistics(self, text: str) -> Dict:
        """Get statistics about the processed text."""
        result = self.process_clinical_text(text, enable_ai=False)

        entities = result.get('entities', {})
        total_entities = sum(len(items) for items in entities.values())

        return {
            'text_length': len(text),
            'cleaned_length': len(result.get('cleaned_text', '')),
            'total_entities': total_entities,
            'entity_breakdown': {k: len(v) for k, v in entities.items()},
            'section_count': len(result.get('sections', {})),
            'has_critical_findings': result.get('urgency') in ['EMERGENCY', 'URGENT'],
            'red_flag_count': len(result.get('red_flags', [])),
            'risk_factor_count': len(result.get('risk_factors', []))
        }
