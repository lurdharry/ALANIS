# src/preprocessing/medical_text_cleaner.py
"""
Medical Text Cleaner Module
============================
Cleans and normalizes medical text from Nigerian healthcare records.
Handles abbreviations, typos, local terminology, and text structure.
"""

import re
import unicodedata
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


# ============================================
# DATA CLASSES
# ============================================

@dataclass
class TextSection:
    """Represents a section of a medical document"""
    name: str           # Section name (e.g., "chief_complaint")
    content: str        # Section text content
    start_pos: int      # Starting position in original text
    end_pos: int        # Ending position in original text
    confidence: float   # Confidence in section detection (0-1)


@dataclass
class CleaningOptions:
    """Configuration options for text cleaning"""
    lowercase: bool = True
    expand_abbreviations: bool = True
    normalize_nigerian_terms: bool = True
    fix_typos: bool = True
    remove_extra_spaces: bool = True
    remove_phi: bool = True  # Personal Health Information
    preserve_structure: bool = False  # Keep paragraphs/formatting


@dataclass
class TextStatistics:
    """Statistics about the text cleaning process"""
    original_length: int
    cleaned_length: int
    abbreviations_expanded: int
    typos_fixed: int
    nigerian_terms_normalized: int
    sections_found: int
    phi_removed: int


# ============================================
# MAIN CLEANER CLASS
# ============================================

class MedicalTextCleaner:
    """
    Cleans and normalizes medical text for NLP processing.
    Optimized for Nigerian healthcare terminology and patterns.
    """

    def __init__(self):
        """Initialize the cleaner with Nigerian medical terminology"""
        self._initialize_abbreviations()
        self._initialize_nigerian_terms()
        self._initialize_typo_corrections()
        self._initialize_section_patterns()
        self.stats = None  # Will store cleaning statistics

    # ============================================
    # INITIALIZATION METHODS
    # ============================================

    def _initialize_abbreviations(self):
        """Common medical abbreviations in Nigerian healthcare"""
        self.abbreviations = {
            # Examination & History
            "pt": "patient",
            "pts": "patients",
            "hx": "history",
            "pmh": "past medical history",
            "hpc": "history of presenting complaint",
            "c/o": "complains of",
            "o/e": "on examination",

            # Vital Signs
            "bp": "blood pressure",
            "hr": "heart rate",
            "rr": "respiratory rate",
            "temp": "temperature",
            "spo2": "oxygen saturation",

            # Diagnosis & Treatment
            "dx": "diagnosis",
            "ddx": "differential diagnosis",
            "rx": "prescription",
            "tx": "treatment",
            "mx": "management",

            # Laboratory
            "fbc": "full blood count",
            "lft": "liver function test",
            "rft": "renal function test",
            "rbs": "random blood sugar",
            "fbs": "fasting blood sugar",
            "mp": "malaria parasite",

            # Nigerian Specific
            "ors": "oral rehydration solution",
            "act": "artemisinin combination therapy",
            "art": "antiretroviral therapy",
            "dots": "directly observed treatment short-course",
            "pmtct": "prevention of mother to child transmission",

            # Time
            "od": "once daily",
            "bd": "twice daily",
            "tid": "three times daily",
            "qid": "four times daily",
            "prn": "as needed",
            "stat": "immediately",
        }

    def _initialize_nigerian_terms(self):
        """Nigerian local medical terms and their standard equivalents"""
        self.nigerian_terms = {
            # Common local disease names
            "apollo": "acute hemorrhagic conjunctivitis",
            "jedi jedi": "hemorrhoids",
            "iba": "malaria",
            "yellow fever": "yellow fever",
            "black water fever": "severe malaria with hemoglobinuria",

            # Symptoms in local parlance
            "body dey hot": "fever",
            "belle dey run": "diarrhea",
            "body no correct": "malaise",
            "head dey turn me": "dizziness",

            # Local medication names
            "alabukun": "aspirin caffeine compound",
            "agbo": "herbal mixture",
            "gbogbonise": "herbal medicine",
        }

    def _initialize_typo_corrections(self):
        """Common typos and misspellings in medical records"""
        self.typo_corrections = {
            "maleria": "malaria",
            "malaira": "malaria",
            "typoid": "typhoid",
            "thyphoid": "typhoid",
            "diabetis": "diabetes",
            "diabeties": "diabetes",
            "presure": "pressure",
            "preasure": "pressure",
            "hypatitis": "hepatitis",
            "hepatitus": "hepatitis",
            "newmonia": "pneumonia",
            "neumonia": "pneumonia",
            "tuberclosis": "tuberculosis",
            "tubeculosis": "tuberculosis",
            "diarhea": "diarrhea",
            "diarehea": "diarrhea",
            "vomitting": "vomiting",
            "vommiting": "vomiting",
        }

    def _initialize_section_patterns(self):
        """Patterns to identify medical document sections"""
        self.section_patterns = {
            "chief_complaint": [
                r"chief\s+complaint",
                r"presenting\s+complaint",
                r"c/o",
                r"reason\s+for\s+visit",
            ],
            "history": [
                r"history\s+of\s+present",
                r"hpi",
                r"present\s+history",
                r"medical\s+history",
            ],
            "examination": [
                r"physical\s+exam",
                r"on\s+examination",
                r"o/e",
                r"clinical\s+findings",
            ],
            "investigation": [
                r"investigation",
                r"laboratory",
                r"test\s+results",
                r"lab\s+results",
            ],
            "diagnosis": [
                r"diagnosis",
                r"impression",
                r"assessment",
                r"clinical\s+diagnosis",
            ],
            "plan": [
                r"plan",
                r"treatment",
                r"management",
                r"recommendation",
            ],
        }

    # ============================================
    # MAIN CLEANING METHOD
    # ============================================

    def clean(self, text: str, options: Optional[CleaningOptions] = None) -> str:
        """
        Main method to clean medical text

        Args:
            text: Raw medical text
            options: Cleaning configuration options

        Returns:
            Cleaned text
        """
        if not text:
            return ""

        # Use default options if none provided
        if options is None:
            options = CleaningOptions()

        # Initialize statistics
        self.stats = TextStatistics(
            original_length=len(text),
            cleaned_length=0,
            abbreviations_expanded=0,
            typos_fixed=0,
            nigerian_terms_normalized=0,
            sections_found=0,
            phi_removed=0
        )

        # Apply cleaning steps in order
        if options.lowercase:
            text = text.lower()

        if options.remove_phi:
            text, phi_count = self._remove_phi(text)
            self.stats.phi_removed = phi_count

        if options.fix_typos:
            text, typo_count = self._fix_typos(text)
            self.stats.typos_fixed = typo_count

        if options.normalize_nigerian_terms:
            text, term_count = self._normalize_nigerian_terms(text)
            self.stats.nigerian_terms_normalized = term_count

        if options.expand_abbreviations:
            text, abbr_count = self._expand_abbreviations(text)
            self.stats.abbreviations_expanded = abbr_count

        if options.remove_extra_spaces:
            text = self._normalize_whitespace(text, options.preserve_structure)

        # Fix encoding issues
        text = self._fix_encoding(text)

        # Update final statistics
        self.stats.cleaned_length = len(text)

        logger.info(
            f"Text cleaned: {self.stats.original_length} -> {self.stats.cleaned_length} chars")

        return text.strip()

    # ============================================
    # CLEANING METHODS
    # ============================================

    def _expand_abbreviations(self, text: str) -> Tuple[str, int]:
        """Expand medical abbreviations"""
        count = 0
        # Sort by length to handle longer abbreviations first
        sorted_abbrevs = sorted(self.abbreviations.items(),
                                key=lambda x: len(x[0]),
                                reverse=True)

        for abbr, full_form in sorted_abbrevs:
            # Use word boundaries for accurate matching
            pattern = r'\b' + re.escape(abbr) + r'\b'

            # Count matches before replacement
            matches = len(re.findall(pattern, text, re.IGNORECASE))
            if matches > 0:
                count += matches
                text = re.sub(pattern, full_form, text, flags=re.IGNORECASE)

        return text, count

    def _normalize_nigerian_terms(self, text: str) -> Tuple[str, int]:
        """Normalize Nigerian local medical terms"""
        count = 0

        for local_term, standard_term in self.nigerian_terms.items():
            if local_term in text.lower():
                count += text.lower().count(local_term)
                # Case-insensitive replacement
                pattern = re.compile(re.escape(local_term), re.IGNORECASE)
                text = pattern.sub(standard_term, text)

        return text, count

    def _fix_typos(self, text: str) -> Tuple[str, int]:
        """Fix common medical typos"""
        count = 0

        for typo, correct in self.typo_corrections.items():
            pattern = r'\b' + re.escape(typo) + r'\b'
            matches = len(re.findall(pattern, text, re.IGNORECASE))
            if matches > 0:
                count += matches
                text = re.sub(pattern, correct, text, flags=re.IGNORECASE)

        return text, count

    def _remove_phi(self, text: str) -> Tuple[str, int]:
        """Remove potential Personal Health Information"""
        count = 0

        # Patterns for PHI
        phi_patterns = [
            # Phone numbers (Nigerian format)
            (r'\b0[789]0\d{8}\b', '[PHONE]'),
            (r'\b\+234\d{10}\b', '[PHONE]'),

            # Email addresses
            (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]'),

            # National ID numbers
            (r'\b\d{11}\b', '[ID]'),

            # Dates of birth (various formats)
            (r'\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b', '[DATE]'),

            # Names after certain keywords
            (r'(?:patient name|name)[\s:]+[A-Z][a-z]+ [A-Z][a-z]+', '[NAME]'),

            # Addresses
            (r'\b\d+\s+[A-Z][a-z]+\s+(?:Street|Road|Avenue|Close)\b', '[ADDRESS]'),
        ]

        for pattern, replacement in phi_patterns:
            matches = len(re.findall(pattern, text, re.IGNORECASE))
            if matches > 0:
                count += matches
                text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

        return text, count

    def _normalize_whitespace(self, text: str, preserve_structure: bool) -> str:
        """Normalize whitespace in text"""
        if preserve_structure:
            # Keep paragraph breaks
            # Normalize spaces within lines
            text = re.sub(r'[ \t]+', ' ', text)
            text = re.sub(r'\n{3,}', '\n\n', text)  # Max 2 newlines
        else:
            # Collapse all whitespace
            text = re.sub(r'\s+', ' ', text)

        return text

    def _fix_encoding(self, text: str) -> str:
        """Fix common encoding issues"""
        # Common encoding errors from copy-paste
        replacements = {
            'â€™': "'",
            'â€œ': '"',
            'â€': '"',
            'â€"': '-',
            'Â°': '°',
            'Ã—': 'x',
            '\u2019': "'",
            '\u2018': "'",
            '\u201c': '"',
            '\u201d': '"',
        }

        for bad, good in replacements.items():
            text = text.replace(bad, good)

        # Normalize unicode
        text = unicodedata.normalize('NFKD', text)

        return text

    # ============================================
    # SECTION EXTRACTION
    # ============================================

    def extract_sections(self, text: str) -> Dict[str, str]:
        """
        Extract standard sections from medical document

        Args:
            text: Medical document text

        Returns:
            Dictionary mapping section names to content
        """
        sections = {}
        text_lower = text.lower()

        # Find all section headers and positions
        section_positions = []

        for section_name, patterns in self.section_patterns.items():
            for pattern in patterns:
                for match in re.finditer(pattern, text_lower):
                    section_positions.append({
                        'name': section_name,
                        'start': match.start(),
                        'end': match.end()
                    })

        # Sort by position
        section_positions.sort(key=lambda x: x['start'])

        # Extract content between sections
        for i, section in enumerate(section_positions):
            start = section['end']

            # Find end (start of next section or end of text)
            if i < len(section_positions) - 1:
                end = section_positions[i + 1]['start']
            else:
                end = len(text)

            # Extract and clean content
            content = text[start:end].strip()
            # Remove leading punctuation
            content = re.sub(r'^[:;\-\s]+', '', content)

            # Store section
            section_name = section['name']
            if section_name in sections:
                sections[section_name] += '\n' + content
            else:
                sections[section_name] = content

        # If no sections found, treat as unstructured
        if not sections:
            sections['unstructured'] = text

        # Update statistics
        if self.stats:
            self.stats.sections_found = len(sections)

        return sections

    # ============================================
    # UTILITY METHODS
    # ============================================

    def get_statistics(self) -> Optional[TextStatistics]:
        """Get statistics from last cleaning operation"""
        return self.stats

    def validate_text(self, text: str) -> List[str]:
        """
        Validate medical text and return warnings

        Args:
            text: Text to validate

        Returns:
            List of warning messages
        """
        warnings = []

        # Check for empty text
        if not text or not text.strip():
            warnings.append("Text is empty")
            return warnings

        # Check for too short text
        if len(text) < 10:
            warnings.append("Text is very short (< 10 characters)")

        # Check for non-medical content
        medical_keywords = ['patient', 'diagnosis',
                            'treatment', 'symptoms', 'examination']
        if not any(keyword in text.lower() for keyword in medical_keywords):
            warnings.append("Text may not contain medical content")

        # Check for excessive special characters
        special_char_ratio = len(re.findall(
            r'[^a-zA-Z0-9\s]', text)) / len(text)
        if special_char_ratio > 0.3:
            warnings.append("Text contains many special characters")

        # Check for potential corruption
        if text.count('�') > 0:
            warnings.append("Text contains corrupted characters")

        return warnings
