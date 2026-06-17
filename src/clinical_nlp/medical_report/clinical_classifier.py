"""
Clinical Report Classifier
==========================
Classifies medical reports for urgency triage and department routing.
Optimized for Nigerian healthcare system workflows.
"""

from typing import List, Optional
from dataclasses import dataclass, field
from enum import Enum
import logging

logger = logging.getLogger(__name__)

class UrgencyLevel(Enum):
    """Triage urgency levels"""
    CRITICAL = "critical"
    URGENT = "urgent"
    SEMI_URGENT = "semi_urgent"
    ROUTINE = "routine"

    def time_to_treatment(self) -> str:
        """Get recommended time to treatment"""
        times = {
            UrgencyLevel.CRITICAL: "Immediate",
            UrgencyLevel.URGENT: "Within 2 hours",
            UrgencyLevel.SEMI_URGENT: "Within 24 hours",
            UrgencyLevel.ROUTINE: "Scheduled appointment"
        }
        return times.get(self, "Unknown")

class Department(Enum):
    """Hospital departments for patient routing"""
    EMERGENCY = "emergency"
    GENERAL_MEDICINE = "general_medicine"
    PEDIATRICS = "pediatrics"
    OBSTETRICS = "obstetrics"
    SURGERY = "surgery"
    INFECTIOUS_DISEASE = "infectious_disease"
    CARDIOLOGY = "cardiology"
    RESPIRATORY = "respiratory"
    OUTPATIENT = "outpatient"

@dataclass
class ClinicalClassification:
    """Result of clinical classification"""
    urgency: UrgencyLevel
    department: Department
    confidence: float
    risk_factors: List[str] = field(default_factory=list)
    red_flags: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict:
        """Convert to dictionary for API response"""
        return {
            'urgency': self.urgency.value,
            'time_to_treatment': self.urgency.time_to_treatment(),
            'department': self.department.value,
            'confidence': self.confidence,
            'risk_factors': self.risk_factors,
            'red_flags': self.red_flags,
            'recommendations': self.recommendations,
            'reason': self.reason,
        }

    def is_critical(self) -> bool:
        """Check if case needs immediate attention"""
        return self.urgency in [UrgencyLevel.CRITICAL, UrgencyLevel.URGENT]

class ClinicalClassifier:
    """
    Classifies clinical reports for triage and routing.
    Uses rule-based approach optimized for Nigerian healthcare.
    """

    _SERVICE_URGENCY = {
        UrgencyLevel.CRITICAL: "EMERGENCY",
        UrgencyLevel.URGENT: "URGENT",
        UrgencyLevel.SEMI_URGENT: "HIGH",
        UrgencyLevel.ROUTINE: "ROUTINE",
    }

    def __init__(self):
        """Initialize with Nigerian healthcare rules"""
        self._init_urgency_rules()
        self._init_department_rules()
        self._init_red_flags()
        self._init_risk_factors()

    def _init_urgency_rules(self):
        """Initialize urgency classification rules"""

        self.critical_keywords = {
            "chest pain", "heart attack", "cardiac arrest",
            "no pulse", "unresponsive",

            "not breathing", "respiratory arrest", "severe dyspnea",
            "stridor", "cyanosis",

            "unconscious", "seizure", "convulsion", "stroke",
            "altered mental status",

            "severe bleeding", "major trauma", "gunshot", "stab wound",

            "eclampsia", "cord prolapse", "postpartum hemorrhage",

            "sepsis", "septic shock", "meningitis",

            "anaphylaxis", "severe dehydration", "shock"
        }

        self.urgent_keywords = {
            "high fever", "severe malaria", "complicated malaria",

            "severe pain", "acute abdomen",

            "difficulty breathing", "acute asthma",

            "persistent vomiting", "bloody stool", "hematemesis",

            "vaginal bleeding in pregnancy", "preterm labor",

            "diabetic ketoacidosis", "acute psychosis", "suicidal",

            "cerebral malaria", "yellow fever", "lassa fever",
            "snake bite", "scorpion sting",
            "ruptured ectopic", "retained placenta",
            "sickle cell crisis", "vaso-occlusive crisis"
        }

        self.semi_urgent_keywords = {
            "moderate pain", "persistent fever", "dehydration",
            "suspected fracture", "wound", "moderate bleeding"
        }

    def _init_department_rules(self):
        """Initialize department routing rules"""

        self.department_keywords = {
            Department.EMERGENCY: [
                "trauma", "accident", "unconscious", "arrest",
                "severe bleeding", "shock"
            ],

            Department.PEDIATRICS: [
                "child", "infant", "pediatric", "neonate", "baby",
                "immunization", "growth monitoring"
            ],

            Department.OBSTETRICS: [
                "pregnant", "pregnancy", "antenatal", "postnatal",
                "delivery", "labor", "miscarriage"
            ],

            Department.INFECTIOUS_DISEASE: [
                "malaria", "typhoid", "tuberculosis", "hiv", "cholera",
                "meningitis", "hepatitis"
            ],

            Department.SURGERY: [
                "appendicitis", "hernia", "abscess", "fracture",
                "laceration", "foreign body"
            ],

            Department.CARDIOLOGY: [
                "chest pain", "palpitation", "hypertension",
                "heart failure", "cardiac"
            ],

            Department.RESPIRATORY: [
                "asthma", "pneumonia", "copd", "tuberculosis",
                "cough", "dyspnea"
            ]
        }

    def _init_red_flags(self):
        """Initialize red flag symptoms"""

        self.red_flags = {
            "severe_dehydration": [
                "sunken eyes", "skin tenting", "no urine output"
            ],
            "meningitis": [
                "neck stiffness", "photophobia", "kernig sign", "brudzinski"
            ],
            "severe_malaria": [
                "altered consciousness", "convulsions", "severe anemia",
                "respiratory distress", "jaundice"
            ],
            "diabetic_emergency": [
                "fruity breath", "kussmaul breathing", "altered mental"
            ],
            "stroke": [
                "facial droop", "arm weakness", "speech difficulty"
            ],
            "acute_abdomen": [
                "rigid abdomen", "rebound tenderness", "guarding"
            ]
        }

    def _init_risk_factors(self):
        """Initialize patient risk factors"""

        self.risk_factor_keywords = {
            "age_extremes": ["infant", "neonate", "elderly", ">65", "<1 year"],
            "pregnancy": ["pregnant", "gravida", "antenatal"],
            "immunocompromised": ["hiv", "aids", "chemotherapy"],
            "chronic_disease": ["diabetes", "hypertension", "heart disease"],
            "malnutrition": ["malnourished", "underweight", "kwashiorkor"]
        }

    def classify(self,
                 text: str,
                 entities: dict = None,
                 patient_age: Optional[int] = None,
                 patient_gender: Optional[str] = None) -> dict:
        """
        Classify clinical report for urgency and routing

        Args:
            text: Clinical report text
            patient_age: Patient age (optional)
            patient_gender: Patient gender (optional)

        Returns:
            ClinicalClassification with urgency and department
        """

        text_lower = text.lower()

        urgency, urgency_reason = self._classify_urgency(text_lower)

        department = self._classify_department(text_lower, patient_age)

        red_flags = self._check_red_flags(text_lower)

        risk_factors = self._identify_risk_factors(text_lower, patient_age)

        recommendations = self._generate_recommendations(
            urgency, department, red_flags, risk_factors
        )

        confidence = self._calculate_confidence(
            text_lower, urgency, department, red_flags
        )

        classification = ClinicalClassification(
            urgency=urgency,
            department=department,
            confidence=confidence,
            risk_factors=risk_factors,
            red_flags=red_flags,
            recommendations=recommendations,
            reason=urgency_reason,
        )

        result = classification.to_dict()
        result["urgency"] = self._SERVICE_URGENCY[urgency]
        result["department"] = department.value.upper()

        logger.info(
            "Classified as %s urgency, route to %s",
            urgency.value,
            department.value,
        )

        return result

    def _classify_department(self, text: str, patient_age: Optional[int]) -> Department:
        """Classify appropriate department"""

        if patient_age:
            if patient_age < 18:
                if any(word in text for word in ["immunization", "growth", "developmental"]):
                    return Department.PEDIATRICS

        department_scores = {}

        for dept, keywords in self.department_keywords.items():
            score = sum(1 for keyword in keywords if keyword in text)
            if score > 0:
                department_scores[dept] = score

        if department_scores:
            return max(department_scores, key=department_scores.get)

        return Department.GENERAL_MEDICINE

    def _check_red_flags(self, text: str) -> List[str]:
        """Check for red flag symptoms"""

        detected_red_flags = []

        for condition, symptoms in self.red_flags.items():
            present_symptoms = [s for s in symptoms if s in text]

            if len(present_symptoms) >= 2:
                detected_red_flags.append(
                    f"{condition}: {', '.join(present_symptoms)}"
                )

        return detected_red_flags

    def _identify_risk_factors(self,
                               text: str,
                               patient_age: Optional[int]) -> List[str]:
        """Identify patient risk factors"""

        risk_factors = []

        for factor, keywords in self.risk_factor_keywords.items():
            if any(keyword in text for keyword in keywords):
                risk_factors.append(factor)

        if patient_age:
            if patient_age < 1:
                risk_factors.append("infant")
            elif patient_age < 5:
                risk_factors.append("under_five")
            elif patient_age > 65:
                risk_factors.append("elderly")

        return risk_factors

    def _generate_recommendations(self,
                                  urgency: UrgencyLevel,
                                  department: Department,
                                  red_flags: List[str],
                                  risk_factors: List[str]) -> List[str]:
        """Generate clinical recommendations"""

        recommendations = []

        if urgency == UrgencyLevel.CRITICAL:
            recommendations.append("Immediate medical attention required")
            recommendations.append("Activate emergency response")
            recommendations.append("Continuous monitoring required")
        elif urgency == UrgencyLevel.URGENT:
            recommendations.append("Urgent evaluation needed")
            recommendations.append("Monitor vital signs")

        if red_flags:
            recommendations.append("Red flags detected - expedite care")
            if any("meningitis" in flag for flag in red_flags):
                recommendations.append("Isolate patient - possible meningitis")

        if department == Department.INFECTIOUS_DISEASE:
            recommendations.append("Use infection control precautions")
        elif department == Department.OBSTETRICS:
            recommendations.append("Ensure obstetric team availability")

        if "pregnancy" in risk_factors:
            recommendations.append("Consider obstetric consultation")
        if "infant" in risk_factors or "elderly" in risk_factors:
            recommendations.append("Age-appropriate care required")

        return recommendations

    def _calculate_confidence(self,
                              text: str,
                              urgency: UrgencyLevel,
                              department: Department,
                              red_flags: List[str]) -> float:
        """Calculate classification confidence"""

        confidence = 0.5

        if urgency in [UrgencyLevel.CRITICAL, UrgencyLevel.URGENT]:
            confidence += 0.2

        if red_flags:
            confidence += 0.15

        if len(text) > 100:
            confidence += 0.1

        if department != Department.GENERAL_MEDICINE:
            confidence += 0.05

        return min(confidence, 1.0)

    def _classify_urgency(self, text: str):
        """Classify urgency level - compatible with Python < 3.10"""

        for keyword in self.critical_keywords:
            if keyword in text:
                return UrgencyLevel.CRITICAL, f"Critical condition: {keyword}"

        for keyword in self.urgent_keywords:
            if keyword in text:
                return UrgencyLevel.URGENT, f"Urgent condition: {keyword}"

        for keyword in self.semi_urgent_keywords:
            if keyword in text:
                return UrgencyLevel.SEMI_URGENT, f"Semi-urgent: {keyword}"

        return UrgencyLevel.ROUTINE, "No urgent conditions detected"

    def _score_urgency(self, text: str) -> dict:
        """Score each urgency level"""
        scores = {
            UrgencyLevel.CRITICAL: 0,
            UrgencyLevel.URGENT: 0,
            UrgencyLevel.SEMI_URGENT: 0,
            UrgencyLevel.ROUTINE: 0
        }

        for keyword in self.critical_keywords:
            if keyword in text:
                scores[UrgencyLevel.CRITICAL] += 10

        for keyword in self.urgent_keywords:
            if keyword in text:
                scores[UrgencyLevel.URGENT] += 5

        return max(scores, key=scores.get)
