"""
Medical Entity Extractor Module
================================
Extracts and identifies medical entities from Nigerian healthcare text.
Uses pattern matching and rule-based NER optimized for local context.
"""

import re
from typing import List, Optional
from dataclasses import dataclass, field
from enum import Enum
import logging

logger = logging.getLogger(__name__)


# ============================================
# ENUMS AND DATA CLASSES
# ============================================

class EntityType(Enum):
    """Types of medical entities we can extract"""
    MEDICATION = "medication"
    CONDITION = "condition"
    SYMPTOM = "symptom"
    VITAL_SIGN = "vital_sign"
    DOSAGE = "dosage"
    FREQUENCY = "frequency"
    DURATION = "duration"
    LAB_TEST = "lab_test"
    LAB_VALUE = "lab_value"
    ANATOMY = "anatomy"
    PROCEDURE = "procedure"


@dataclass
class MedicalEntity:
    """Represents a single medical entity found in text"""
    text: str                    # The actual text found
    type: EntityType             # What type of entity
    start_pos: int              # Starting position in text
    end_pos: int                # Ending position in text
    confidence: float = 1.0     # Confidence score (0-1)
    normalized: str = None      # Normalized/standard form
    context: str = None         # Surrounding text context
    attributes: dict = field(default_factory=dict)  # Additional properties

    def __repr__(self):
        return f"MedicalEntity('{self.text}', {self.type.value}, [{self.start_pos}:{self.end_pos}])"

    @property
    def is_negated(self) -> bool:
        """Check if entity is negated (e.g., 'no fever')"""
        return self.attributes.get('negated', False)


@dataclass
class EntityRelation:
    """Represents a relationship between two entities"""
    entity1: MedicalEntity
    entity2: MedicalEntity
    relation_type: str          # e.g., "has_dosage", "treats", "indicates"
    confidence: float = 1.0

    def __repr__(self):
        return f"EntityRelation({self.entity1.text} --{self.relation_type}--> {self.entity2.text})"


@dataclass
class ExtractionResult:
    """Complete result of entity extraction"""
    entities: List[MedicalEntity]
    relations: List[EntityRelation]
    metadata: dict = field(default_factory=dict)

    def get_entities_by_type(self, entity_type: EntityType) -> List[MedicalEntity]:
        """Filter entities by type"""
        return [e for e in self.entities if e.type == entity_type]

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization"""
        return {
            'entities': [
                {
                    'text': e.text,
                    'type': e.type.value,
                    'start': e.start_pos,
                    'end': e.end_pos,
                    'confidence': e.confidence,
                    'attributes': e.attributes
                } for e in self.entities
            ],
            'relations': [
                {
                    'entity1': r.entity1.text,
                    'entity2': r.entity2.text,
                    'type': r.relation_type,
                    'confidence': r.confidence
                } for r in self.relations
            ],
            'metadata': self.metadata
        }


class MedicalEntityExtractor:
    """
    Extracts medical entities from text using rule-based NER.
    Optimized for Nigerian healthcare terminology and patterns.
    """

    def __init__(self):
        """Initialize with Nigerian medical knowledge base"""
        self._init_medications()
        self._init_conditions()
        self._init_symptoms()
        self._init_lab_tests()
        self._init_patterns()
        logger.info("Medical entity extractor initialized")

    # ============================================
    # KNOWLEDGE BASE INITIALIZATION
    # ============================================

    def _init_medications(self):
        """Nigerian medication database"""
        self.medications = {
            # Antimalarials (very common in Nigeria)
            "coartem": {"category": "antimalarial", "generic": "artemether-lumefantrine"},
            "lonart": {"category": "antimalarial", "generic": "artemether-lumefantrine"},
            "amartem": {"category": "antimalarial", "generic": "artemether-lumefantrine"},
            "artesunate": {"category": "antimalarial"},
            "quinine": {"category": "antimalarial"},
            "chloroquine": {"category": "antimalarial"},

            # Common antibiotics
            "amoxicillin": {"category": "antibiotic"},
            "amoxil": {"category": "antibiotic", "generic": "amoxicillin"},
            "augmentin": {"category": "antibiotic", "generic": "amoxicillin-clavulanate"},
            "flagyl": {"category": "antibiotic", "generic": "metronidazole"},
            "metronidazole": {"category": "antibiotic"},
            "ciprofloxacin": {"category": "antibiotic"},
            "azithromycin": {"category": "antibiotic"},
            "ceftriaxone": {"category": "antibiotic"},
            "doxycycline": {"category": "antibiotic"},

            # Pain/Fever medications
            "paracetamol": {"category": "analgesic"},
            "panadol": {"category": "analgesic", "generic": "paracetamol"},
            "ibuprofen": {"category": "nsaid"},
            "diclofenac": {"category": "nsaid"},
            "aspirin": {"category": "nsaid"},
            "tramadol": {"category": "opioid"},

            # Chronic disease medications
            "metformin": {"category": "antidiabetic"},
            "glibenclamide": {"category": "antidiabetic"},
            "amlodipine": {"category": "antihypertensive"},
            "lisinopril": {"category": "antihypertensive"},
            "atenolol": {"category": "antihypertensive"},

            # Others
            "ors": {"category": "rehydration", "full": "oral rehydration solution"},
            "omeprazole": {"category": "ppi"},
            "vitamin c": {"category": "supplement"},
            "folic acid": {"category": "supplement"},
            "ferrous sulfate": {"category": "supplement"},

            "emzor paracetamol": {"category": "analgesic", "generic": "paracetamol"},
            "m&b": {"category": "analgesic", "generic": "paracetamol"},
            "boska": {"category": "analgesic", "generic": "paracetamol"},
            "procold": {"category": "cold_medicine"},
            "coflin": {"category": "cough_syrup"},
            "benylin": {"category": "cough_syrup"},
            "strepsils": {"category": "throat_lozenge"},
            "funbact": {"category": "antifungal"},
            "postinor": {"category": "emergency_contraception"},
            "ampiclox": {"category": "antibiotic", "generic": "ampicillin-cloxacillin"},
            "septrin": {"category": "antibiotic", "generic": "co-trimoxazole"},
        }

    def _init_conditions(self):
        """Common conditions in Nigerian healthcare"""
        self.conditions = {
            # Infectious diseases (high prevalence)
            "malaria": {"category": "infectious", "icd10": "B50-B54"},
            "typhoid": {"category": "infectious", "icd10": "A01.0"},
            "typhoid fever": {"category": "infectious", "icd10": "A01.0"},
            "tuberculosis": {"category": "infectious", "icd10": "A15-A19"},
            "tb": {"category": "infectious", "full": "tuberculosis"},
            "pneumonia": {"category": "respiratory", "icd10": "J12-J18"},
            "hiv": {"category": "infectious", "icd10": "B20-B24"},
            "aids": {"category": "infectious", "icd10": "B20-B24"},
            "hepatitis": {"category": "infectious", "icd10": "B15-B19"},
            "cholera": {"category": "infectious", "icd10": "A00"},
            "meningitis": {"category": "infectious", "icd10": "A39"},

            # Non-communicable diseases
            "hypertension": {"category": "cardiovascular", "icd10": "I10-I15"},
            "diabetes": {"category": "endocrine", "icd10": "E10-E14"},
            "diabetes mellitus": {"category": "endocrine", "icd10": "E10-E14"},
            "asthma": {"category": "respiratory", "icd10": "J45"},
            "sickle cell": {"category": "hematologic", "icd10": "D57"},
            "stroke": {"category": "cardiovascular", "icd10": "I60-I69"},

            # Common presentations
            "gastroenteritis": {"category": "gi", "icd10": "A09"},
            "uti": {"category": "genitourinary", "full": "urinary tract infection"},
            "urinary tract infection": {"category": "genitourinary", "icd10": "N39.0"},
            "anemia": {"category": "hematologic", "icd10": "D50-D64"},
            "peptic ulcer": {"category": "gi", "icd10": "K27"},
        }

    def _init_symptoms(self):
        """Common symptoms in Nigerian patients"""
        self.symptoms = {
            # General symptoms
            "fever", "chills", "rigors", "sweating", "night sweats",
            "weakness", "fatigue", "malaise", "weight loss",

            # Pain symptoms
            "headache", "body pain", "abdominal pain", "chest pain",
            "back pain", "joint pain", "muscle aches",

            # GI symptoms
            "nausea", "vomiting", "diarrhea", "constipation",
            "loss of appetite", "bloating",

            # Respiratory symptoms
            "cough", "breathlessness", "dyspnea", "wheezing",
            "sputum", "hemoptysis",

            # Other symptoms
            "dizziness", "palpitations", "edema", "rash", "jaundice",
        }

    def _init_lab_tests(self):
        """Common laboratory tests in Nigeria"""
        self.lab_tests = {
            # Routine tests
            "fbc": "full blood count",
            "pcv": "packed cell volume",
            "wbc": "white blood cell count",
            "rbs": "random blood sugar",
            "fbs": "fasting blood sugar",

            # Specific disease tests
            "mp": "malaria parasite",
            "widal": "widal test",
            "widal test": "typhoid test",
            "mantoux": "tuberculosis test",
            "hiv test": "hiv screening",
            "vdrl": "syphilis test",

            # Chemistry
            "lft": "liver function test",
            "kft": "kidney function test",
            "e/u/cr": "electrolytes urea creatinine",
            "lipid profile": "cholesterol test",

            # Others
            "urinalysis": "urine test",
            "stool test": "stool analysis",
            "blood culture": "bacterial culture",
            "chest xray": "chest radiograph",
            "ecg": "electrocardiogram",
        }

    def _init_patterns(self):
        """Regex patterns for entity extraction"""
        self.patterns = {
            # Vital signs patterns
            'blood_pressure': r'\b(\d{2,3})[/\\](\d{2,3})\s*(?:mmHg|mm Hg)?\b',
            'temperature': r'\b(3[5-9]|4[0-2])(?:\.\d)?\s*°?[CF]?\b',
            'pulse': r'\b(?:pulse:?\s*)?(\d{2,3})\s*(?:bpm|/min|beats/min)\b',
            'weight': r'\b(\d{1,3}(?:\.\d)?)\s*(?:kg|kilograms?)\b',
            'height': r'\b(\d{1,2}(?:\.\d)?)\s*(?:m|cm|meters?|centimeters?)\b',
            'resp_rate': r'\bRR:?\s*(\d{1,2})\b',
            'spo2': r'\b(?:SpO2|O2 sat)[:\s]*(\d{2,3})%?\b',

            # Dosage patterns
            'dosage': r'\b(\d+(?:\.\d+)?)\s*(mg|g|ml|mcg|units?|IU)\b',
            'frequency': r'\b(od|bd|tid|qid|qds|prn|stat|daily|twice|three times)\b',
            'duration': r'\b(?:for|x)\s*(\d+)\s*(days?|weeks?|months?)\b',

            # Lab value patterns
            'lab_value': r'\b(\d+(?:\.\d+)?)\s*([a-zA-Z/%]+)\b',

            # Negation pattern
            'negation': r'\b(no|not|denies|denied|negative|without|absent)\b',
        }

    def extract_all(self, text: str) -> ExtractionResult:
        """
        Extract all medical entities from text

        Args:
            text: Medical text to analyze

        Returns:
            ExtractionResult with entities and relations
        """
        entities = []

        # Extract different entity types
        entities.extend(self._extract_medications(text))
        entities.extend(self._extract_conditions(text))
        entities.extend(self._extract_symptoms(text))
        entities.extend(self._extract_vital_signs(text))
        entities.extend(self._extract_lab_tests(text))
        entities.extend(self._extract_dosages(text))

        # Remove duplicates and overlaps
        entities = self._remove_overlaps(entities)

        # Find relations between entities
        relations = self._find_relations(entities)

        # Create result
        result = ExtractionResult(
            entities=entities,
            relations=relations,
            metadata={
                'text_length': len(text),
                'entity_count': len(entities),
                'relation_count': len(relations)
            }
        )

        logger.info(
            f"Extracted {len(entities)} entities and {len(relations)} relations")

        return result

    # ============================================
    # ENTITY EXTRACTION METHODS
    # ============================================

    def _extract_medications(self, text: str) -> List[MedicalEntity]:
        """Extract medication mentions"""
        entities = []
        text_lower = text.lower()

        for med_name, med_info in self.medications.items():
            # Look for medication name
            pattern = r'\b' + re.escape(med_name) + r'\b'

            for match in re.finditer(pattern, text_lower):
                actual_text = text[match.start():match.end()]
                entity = MedicalEntity(
                    text=actual_text,
                    type=EntityType.MEDICATION,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    normalized=med_info.get('generic', med_name),
                    attributes=med_info.copy()
                )

                # Check if negated
                if self._is_negated(text_lower, match.start()):
                    entity.attributes['negated'] = True

                # Get context
                entity.context = self._get_context(
                    text, match.start(), match.end())

                entities.append(entity)

        return entities

    def _extract_conditions(self, text: str) -> List[MedicalEntity]:
        """Extract medical conditions/diagnoses"""
        entities = []
        text_lower = text.lower()

        for condition, info in self.conditions.items():
            pattern = r'\b' + re.escape(condition) + r'\b'

            for match in re.finditer(pattern, text_lower):
                entity = MedicalEntity(
                    text=text[match.start():match.end()],
                    type=EntityType.CONDITION,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    normalized=info.get('full', condition),
                    attributes=info
                )

                # Check if negated
                if self._is_negated(text_lower, match.start()):
                    entity.attributes['negated'] = True

                entities.append(entity)

        return entities

    def _extract_symptoms(self, text: str) -> List[MedicalEntity]:
        """Extract symptom mentions"""
        entities = []
        text_lower = text.lower()

        for symptom in self.symptoms:
            pattern = r'\b' + re.escape(symptom) + r'\b'

            for match in re.finditer(pattern, text_lower):
                entity = MedicalEntity(
                    text=text[match.start():match.end()],
                    type=EntityType.SYMPTOM,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    normalized=symptom
                )

                # Check if negated
                if self._is_negated(text_lower, match.start()):
                    entity.attributes['negated'] = True

                # Check for severity modifiers
                severity = self._get_severity(text_lower, match.start())
                if severity:
                    entity.attributes['severity'] = severity

                entities.append(entity)

        return entities

    def _extract_vital_signs(self, text: str) -> List[MedicalEntity]:
        """Extract vital signs with values"""
        entities = []

        # Blood pressure
        for match in re.finditer(self.patterns['blood_pressure'], text):
            entity = MedicalEntity(
                text=match.group(),
                type=EntityType.VITAL_SIGN,
                start_pos=match.start(),
                end_pos=match.end(),
                attributes={
                    'vital_type': 'blood_pressure',
                    'systolic': int(match.group(1)),
                    'diastolic': int(match.group(2))
                }
            )
            entities.append(entity)

        # Temperature
        for match in re.finditer(self.patterns['temperature'], text, re.IGNORECASE):
            entity = MedicalEntity(
                text=match.group(),
                type=EntityType.VITAL_SIGN,
                start_pos=match.start(),
                end_pos=match.end(),
                attributes={
                    'vital_type': 'temperature',
                    'value': float(match.group(1)),
                    'unit': match.group(2) if len(match.groups()) > 1 else 'C'
                }
            )
            entities.append(entity)

        # Pulse
        for match in re.finditer(self.patterns['pulse'], text, re.IGNORECASE):
            entity = MedicalEntity(
                text=match.group(),
                type=EntityType.VITAL_SIGN,
                start_pos=match.start(),
                end_pos=match.end(),
                attributes={
                    'vital_type': 'pulse',
                    'value': int(match.group(1))
                }
            )
            entities.append(entity)

        return entities

    def _extract_lab_tests(self, text: str) -> List[MedicalEntity]:
        """Extract laboratory test mentions"""
        entities = []
        text_lower = text.lower()

        for test_abbr, test_full in self.lab_tests.items():
            pattern = r'\b' + re.escape(test_abbr) + r'\b'

            for match in re.finditer(pattern, text_lower):
                entity = MedicalEntity(
                    text=text[match.start():match.end()],
                    type=EntityType.LAB_TEST,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    normalized=test_full
                )

                # Look for result after test
                result = self._get_test_result(text, match.end())
                if result:
                    entity.attributes['result'] = result

                entities.append(entity)

        return entities

    def _extract_dosages(self, text: str) -> List[MedicalEntity]:
        """Extract dosage information"""
        entities = []

        # Dosage amounts
        for match in re.finditer(self.patterns['dosage'], text, re.IGNORECASE):
            entity = MedicalEntity(
                text=match.group(),
                type=EntityType.DOSAGE,
                start_pos=match.start(),
                end_pos=match.end(),
                attributes={
                    'amount': float(match.group(1)),
                    'unit': match.group(2)
                }
            )
            entities.append(entity)

        # Frequency
        for match in re.finditer(self.patterns['frequency'], text, re.IGNORECASE):
            entity = MedicalEntity(
                text=match.group(),
                type=EntityType.FREQUENCY,
                start_pos=match.start(),
                end_pos=match.end(),
                normalized=match.group().lower()
            )
            entities.append(entity)

        # Duration
        for match in re.finditer(self.patterns['duration'], text, re.IGNORECASE):
            entity = MedicalEntity(
                text=match.group(),
                type=EntityType.DURATION,
                start_pos=match.start(),
                end_pos=match.end(),
                attributes={
                    'value': int(match.group(1)),
                    'unit': match.group(2)
                }
            )
            entities.append(entity)

        return entities

    # ============================================
    # RELATION EXTRACTION
    # ============================================

    def _find_relations(self, entities: List[MedicalEntity]) -> List[EntityRelation]:
        """Find relationships between entities"""
        relations = []

        # Sort entities by position
        entities_sorted = sorted(entities, key=lambda e: e.start_pos)

        for i, entity in enumerate(entities_sorted):
            # Medication-Dosage relations
            if entity.type == EntityType.MEDICATION:
                # Look for dosage after medication
                for j in range(i + 1, min(i + 4, len(entities_sorted))):
                    next_entity = entities_sorted[j]

                    # Check distance (should be close)
                    if next_entity.start_pos - entity.end_pos > 20:
                        break

                    if next_entity.type == EntityType.DOSAGE:
                        relation = EntityRelation(
                            entity1=entity,
                            entity2=next_entity,
                            relation_type="has_dosage"
                        )
                        relations.append(relation)

                    elif next_entity.type == EntityType.FREQUENCY:
                        relation = EntityRelation(
                            entity1=entity,
                            entity2=next_entity,
                            relation_type="has_frequency"
                        )
                        relations.append(relation)

            # Condition-Medication relations (medication treats condition)
            if entity.type == EntityType.CONDITION:
                # Look for medications mentioned nearby
                for j in range(max(0, i - 3), min(i + 4, len(entities_sorted))):
                    if j == i:
                        continue

                    other = entities_sorted[j]
                    if other.type == EntityType.MEDICATION:
                        # Check if they're in same sentence (rough check)
                        if abs(other.start_pos - entity.start_pos) < 100:
                            relation = EntityRelation(
                                entity1=other,
                                entity2=entity,
                                relation_type="treats"
                            )
                            relations.append(relation)

        return relations

    def _is_negated(self, text: str, entity_pos: int, window: int = 30) -> bool:
        """Check if entity is negated"""
        # Look before entity for negation words
        start = max(0, entity_pos - window)
        before_text = text[start:entity_pos]

        negation_pattern = self.patterns['negation']
        return bool(re.search(negation_pattern, before_text, re.IGNORECASE))

    def _get_severity(self, text: str, symptom_pos: int) -> Optional[str]:
        """Get severity modifier for symptom"""
        severity_words = {
            'mild': 'mild',
            'moderate': 'moderate',
            'severe': 'severe',
            'acute': 'acute',
            'chronic': 'chronic',
            'slight': 'mild',
            'extreme': 'severe'
        }

        # Check words before symptom
        start = max(0, symptom_pos - 20)
        before_text = text[start:symptom_pos].lower()

        for word, severity in severity_words.items():
            if word in before_text:
                return severity

        return None

    def _get_test_result(self, text: str, test_end_pos: int) -> Optional[str]:
        """Get test result after test name"""
        # Look ahead for results
        ahead_text = text[test_end_pos:test_end_pos + 30]

        # Check for positive/negative
        if re.search(r'\bpositive\b', ahead_text, re.IGNORECASE):
            return 'positive'
        if re.search(r'\bnegative\b', ahead_text, re.IGNORECASE):
            return 'negative'

        # Check for numeric value
        value_match = re.search(r'[:\s]+(\d+(?:\.\d+)?)', ahead_text)
        if value_match:
            return value_match.group(1)

        return None

    def _get_context(self, text: str, start: int, end: int, window: int = 40) -> str:
        """Get surrounding context for entity"""
        context_start = max(0, start - window)
        context_end = min(len(text), end + window)
        return text[context_start:context_end]

    def _remove_overlaps(self, entities: List[MedicalEntity]) -> List[MedicalEntity]:
        """Remove overlapping entities, keeping the most specific"""
        if not entities:
            return []

        # Sort by start position, then by length (longer first)
        sorted_entities = sorted(
            entities,
            key=lambda e: (e.start_pos, -(e.end_pos - e.start_pos))
        )

        result = []
        last_end = -1

        for entity in sorted_entities:
            # Skip if overlapping with previous
            if entity.start_pos < last_end:
                continue

            result.append(entity)
            last_end = entity.end_pos

        return result

    def extract(self, text: str) -> dict:
        """
        Extract entities and return in dictionary format.
        This method provides compatibility with medical_service.py

        Args:
            text: Medical text to analyze

        Returns:
            Dictionary with entities organized by type
        """
        # Get full extraction result
        result = self.extract_all(text)

        # Organize entities by type for the service layer
        entities_by_type = {
            'symptoms': [],
            'conditions': [],
            'medications': [],
            'vital_signs': [],
            'lab_tests': [],
            'dosages': [],
            'frequencies': [],
            'durations': []
        }

        # Map EntityType to dictionary keys
        type_mapping = {
            EntityType.SYMPTOM: 'symptoms',
            EntityType.CONDITION: 'conditions',
            EntityType.MEDICATION: 'medications',
            EntityType.VITAL_SIGN: 'vital_signs',
            EntityType.LAB_TEST: 'lab_tests',
            EntityType.DOSAGE: 'dosages',
            EntityType.FREQUENCY: 'frequencies',
            EntityType.DURATION: 'durations'
        }

        # Organize entities
        for entity in result.entities:
            key = type_mapping.get(entity.type)
            if key:
                entity_dict = {
                    'text': entity.text,
                    'start': entity.start_pos,
                    'end': entity.end_pos,
                    'confidence': entity.confidence,
                    'normalized': entity.normalized,
                    'attributes': entity.attributes
                }
                entities_by_type[key].append(entity_dict)

        return {
            'entities': entities_by_type,
            'entity_count': len(result.entities),
            'relations': [
                {
                    'entity1': r.entity1.text,
                    'entity2': r.entity2.text,
                    'type': r.relation_type
                }
                for r in result.relations
            ],
            'metadata': result.metadata
        }
