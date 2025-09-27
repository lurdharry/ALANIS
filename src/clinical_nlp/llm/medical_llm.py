# src/clinical_nlp/llm/medical_llm.py
"""
Medical LLM Integration
=======================
Provides AI-powered medical insights using Large Language Models.
Configured for Nigerian healthcare context with local disease patterns.
"""
import re
import json
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import settings


logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Response from LLM API"""
    content: str
    model: str
    usage: Dict[str, int]  # tokens used
    raw_response: Any = None

    def to_dict(self) -> dict:
        """Convert to dictionary"""
        return {
            'content': self.content,
            'model': self.model,
            'usage': self.usage
        }


@dataclass
class DiagnosisSuggestion:
    """AI-suggested diagnosis"""
    primary: str
    differential: List[str]
    confidence: float
    reasoning: str
    recommended_tests: List[str]

    def to_dict(self) -> dict:
        """Convert to dictionary"""
        return {
            'primary_diagnosis': self.primary,
            'differential_diagnosis': self.differential,
            'confidence': self.confidence,
            'reasoning': self.reasoning,
            'recommended_tests': self.recommended_tests
        }


@dataclass
class TreatmentPlan:
    """AI-generated treatment plan"""
    medications: List[Dict[str, str]]  # name, dosage, duration
    interventions: List[str]
    monitoring: List[str]
    follow_up: str
    patient_education: List[str]

    def to_dict(self) -> dict:
        """Convert to dictionary"""
        return {
            'medications': self.medications,
            'interventions': self.interventions,
            'monitoring': self.monitoring,
            'follow_up': self.follow_up,
            'patient_education': self.patient_education
        }


# ============================================
# MAIN LLM CLASS
# ============================================

class MedicalLLM:
    """
    Medical LLM integration for clinical insights.
    Provides diagnosis suggestions, treatment plans, and medical summaries.
    """

    def __init__(self):
        """Initialize LLM with configuration"""
        self.provider = settings.LLM_PROVIDER
        self.model = settings.LLM_MODEL
        self.api_key = settings.LLM_API_KEY

        # Initialize OpenAI client if using OpenAI
        if self.provider == "openai" and self.api_key:
            self.client = OpenAI(api_key=self.api_key)
        # System prompt for Nigerian healthcare
        self.system_prompt = """You are an expert medical AI assistant specializing in Nigerian healthcare.
        Consider the following context:
        - Common conditions: malaria, typhoid, hypertension, diabetes, respiratory infections
        - Available medications: Use drugs commonly available in Nigerian pharmacies
        - Resource constraints: Consider limited diagnostic capabilities in some areas
        - Local practices: Be aware of traditional medicine use alongside modern medicine
        
        Provide practical, evidence-based medical advice suitable for the Nigerian healthcare system.
        Always emphasize when urgent medical attention is needed."""

        logger.info("MedicalLLM initialized with %s provider", self.provider)

    # ============================================
    # MAIN METHODS
    # ============================================

    def suggest_diagnosis(self,
                          symptoms: List[str],
                          history: Optional[str] = None,
                          vitals: Optional[Dict] = None) -> DiagnosisSuggestion:
        """
        Get AI diagnosis suggestions based on symptoms

        Args:
            symptoms: List of symptoms
            history: Patient history (optional)
            vitals: Vital signs (optional)

        Returns:
            DiagnosisSuggestion with differential diagnosis
        """

        if not self.api_key:
            return DiagnosisSuggestion(
                primary="LLM not configured - showing common diagnosis",
                differential=self._get_common_diagnoses(symptoms),
                confidence=0.3,
                reasoning="Based on symptom patterns (AI not available)",
                recommended_tests=["Complete Blood Count", "Malaria Test"]
            )

        prompt = self._build_diagnosis_prompt(symptoms, history, vitals)

        # Get LLM response
        response = self._call_llm(prompt, response_format="json")

        # Parse response
        try:
            content = response.content
            if not content.startswith('{'):
                # Look for JSON in the text
                json_match = re.search(r'\{.*\}', content, re.DOTALL)
                if json_match:
                    content = json_match.group()
                else:
                    # Fallback: create structured response from text
                    return DiagnosisSuggestion(
                        primary=content.split(
                            '\n')[0] if content else "Unknown",
                        differential=[],
                        confidence=0.7,
                        reasoning=content,
                        recommended_tests=[]
                    )
            data = json.loads(content)

            suggestion = DiagnosisSuggestion(
                primary=data.get('primary_diagnosis', 'Unknown'),
                differential=data.get('differential_diagnosis', []),
                confidence=data.get('confidence', 0.5),
                reasoning=data.get('reasoning', ''),
                recommended_tests=data.get('recommended_tests', [])
            )

            logger.info(
                "Generated diagnosis suggestion: %s", suggestion.primary)
            return suggestion

        except (json.JSONDecodeError, KeyError) as e:
            logger.error("Failed to parse diagnosis response: %s", e)

            # Return default suggestion
            return DiagnosisSuggestion(
                primary="Unable to determine",
                differential=[],
                confidence=0.0,
                reasoning="Failed to generate diagnosis",
                recommended_tests=[]
            )

    def generate_treatment_plan(self,
                                diagnosis: str,
                                patient_age: Optional[int] = None,
                                allergies: Optional[List[str]] = None,
                                comorbidities: Optional[List[str]] = None) -> TreatmentPlan:
        """
        Generate treatment plan for diagnosis

        Args:
            diagnosis: Medical diagnosis
            patient_age: Patient age (optional)
            allergies: Patient allergies (optional)
            comorbidities: Other conditions (optional)

        Returns:
            TreatmentPlan with medications and interventions
        """

        # Build prompt
        prompt = self._build_treatment_prompt(
            diagnosis, patient_age, allergies, comorbidities
        )

        # Get LLM response
        response = self._call_llm(prompt, response_format="json")

        # Parse response
        try:
            data = json.loads(response.content)

            plan = TreatmentPlan(
                medications=data.get('medications', []),
                interventions=data.get('interventions', []),
                monitoring=data.get('monitoring', []),
                follow_up=data.get('follow_up', ''),
                patient_education=data.get('patient_education', [])
            )

            logger.info("Generated treatment plan for %s", diagnosis)
            return plan

        except (json.JSONDecodeError, KeyError) as e:
            logger.error("Failed to parse treatment response: %s", e)

            # Return default plan
            return TreatmentPlan(
                medications=[],
                interventions=["Consult healthcare provider"],
                monitoring=["Monitor symptoms"],
                follow_up="As needed",
                patient_education=["Follow medical advice"]
            )

    def summarize_clinical_note(self, text: str) -> str:
        """
        Generate concise summary of clinical note

        Args:
            text: Clinical note text

        Returns:
            Summary string
        """

        prompt = f"""Summarize this clinical note concisely, highlighting:
        1. Chief complaint
        2. Key findings
        3. Diagnosis/Assessment
        4. Treatment plan
        
        Clinical note:
        {text}
        
        Provide a brief, structured summary."""

        response = self._call_llm(prompt)
        return response.content

    def explain_to_patient(self,
                           diagnosis: str,
                           treatment: str,
                           language_level: str = "simple") -> str:
        """
        Explain medical condition in patient-friendly language

        Args:
            diagnosis: Medical diagnosis
            treatment: Treatment plan
            language_level: "simple" or "detailed"

        Returns:
            Patient-friendly explanation
        """

        prompt = f"""Explain this medical information to a patient in {language_level} language:
        
        Diagnosis: {diagnosis}
        Treatment: {treatment}
        
        Use clear, non-medical terms. For Nigerian context, be culturally sensitive.
        Explain what the condition is, why treatment is needed, and what to expect.
        Keep it reassuring but honest."""

        response = self._call_llm(prompt)
        return response.content

    # ============================================
    # PROMPT BUILDERS
    # ============================================

    def _build_diagnosis_prompt(self,
                                symptoms: List[str],
                                history: Optional[str],
                                vitals: Optional[Dict]) -> str:
        """Build prompt for diagnosis suggestion"""

        prompt = """Based on the following clinical presentation, suggest a diagnosis.
        Consider common conditions in Nigeria (malaria, typhoid, etc.).
        
        Symptoms: {symptoms}
        {history_section}
        {vitals_section}
        
        Return JSON with this structure:
        {{
            "primary_diagnosis": "most likely diagnosis",
            "differential_diagnosis": ["other possibility 1", "other possibility 2"],
            "confidence": 0.0-1.0,
            "reasoning": "clinical reasoning",
            "recommended_tests": ["test 1", "test 2"]
        }}"""

        # history if provided
        history_section = ""
        if history:
            history_section = f"\nHistory: {history}"

        # vitals if provided
        vitals_section = ""
        if vitals:
            vitals_section = f"\nVitals: {json.dumps(vitals)}"

        return prompt.format(
            symptoms=", ".join(symptoms),
            history_section=history_section,
            vitals_section=vitals_section
        )

    def _build_treatment_prompt(self,
                                diagnosis: str,
                                patient_age: Optional[int],
                                allergies: Optional[List[str]],
                                comorbidities: Optional[List[str]]) -> str:
        """Build prompt for treatment plan"""

        prompt = """Generate a treatment plan for this diagnosis using medications 
        available in Nigeria. Consider local guidelines and resource availability.
        
        Diagnosis: {diagnosis}
        {age_section}
        {allergy_section}
        {comorbidity_section}
        
        Return JSON with this structure:
        {{
            "medications": [
                {{"name": "drug name", "dosage": "dose", "frequency": "frequency", "duration": "duration"}}
            ],
            "interventions": ["intervention 1", "intervention 2"],
            "monitoring": ["what to monitor"],
            "follow_up": "when to follow up",
            "patient_education": ["education point 1", "education point 2"]
        }}"""

        # sections if provided
        age_section = f"\nPatient age: {patient_age}" if patient_age else ""
        allergy_section = f"\nAllergies: {', '.join(allergies)}" if allergies else ""
        comorbidity_section = f"\nComorbidities: {', '.join(comorbidities)}" if comorbidities else ""

        return prompt.format(
            diagnosis=diagnosis,
            age_section=age_section,
            allergy_section=allergy_section,
            comorbidity_section=comorbidity_section
        )

    def _get_common_diagnoses(self, symptoms: List[str]) -> List[str]:
        """Simple rule-based fallback"""
        symptoms_text = " ".join(symptoms).lower()

        diagnoses = []
        if "fever" in symptoms_text:
            diagnoses.extend(["Malaria", "Typhoid", "Viral infection"])
        if "cough" in symptoms_text:
            diagnoses.extend(["Respiratory infection", "Pneumonia"])
        if "headache" in symptoms_text and "fever" in symptoms_text:
            diagnoses.append("Meningitis (rule out)")

        return diagnoses[:3]
    # ============================================
    # LLM INTERACTION
    # ============================================

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def _call_llm(self,
                  prompt: str,
                  response_format: str = "text") -> LLMResponse:
        """
        Call LLM API with retry logic

        Args:
            prompt: User prompt
            response_format: "text" or "json"

        Returns:
            LLMResponse with content and metadata
        """

        if not self.api_key:
            logger.error("LLM API key not configured")
            return LLMResponse(
                content="LLM not configured",
                model="none",
                usage={"total_tokens": 0}
            )

        try:
            # Call OpenAI API
            if self.provider == "openai":
                messages = [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt}
                ]

                # Make API call
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_completion_tokens=1000
                )

                # Extract response
                content = completion.choices[0].message.content
                usage = {
                    "prompt_tokens": completion.usage.prompt_tokens,
                    "completion_tokens": completion.usage.completion_tokens,
                    "total_tokens": completion.usage.total_tokens
                }

                return LLMResponse(
                    content=content,
                    model=self.model,
                    usage=usage,
                    raw_response=completion
                )

            else:
                # Placeholder for other providers
                logger.warning(
                    "Provider %s not fully implemented", self.provider)
                return LLMResponse(
                    content="Provider not implemented",
                    model=self.model,
                    usage={"total_tokens": 0}
                )

        except Exception as e:
            logger.error("LLM API call failed: %s", e)
            raise

    def validate_response(self, response: str, expected_format: str = "json") -> bool:
        """
        Validate LLM response format

        Args:
            response: Response text
            expected_format: Expected format (json, text)

        Returns:
            True if valid
        """

        if expected_format == "json":
            try:
                json.loads(response)
                return True
            except json.JSONDecodeError:
                return False

        return bool(response and response.strip())
