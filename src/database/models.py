"""
SQLAlchemy Models for Alanis Healthcare NLP System
===================================================
Database schema for Nigerian healthcare data processing.
"""

from sqlalchemy import (
    Column, Integer, String, Text, DateTime, Float,
    JSON, Boolean, ForeignKey, Index, UniqueConstraint
)
from sqlalchemy.orm import relationship, declarative_base
from sqlalchemy.sql import func
import enum

Base = declarative_base()


class UrgencyLevel(str, enum.Enum):
    """Urgency levels for medical cases"""
    EMERGENCY = "EMERGENCY"
    URGENT = "URGENT"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    ROUTINE = "ROUTINE"


class EntityType(str, enum.Enum):
    """Types of medical entities"""
    SYMPTOM = "SYMPTOM"
    CONDITION = "CONDITION"
    DISEASE = "DISEASE"
    DIAGNOSIS = "DIAGNOSIS"
    MEDICATION = "MEDICATION"
    DRUG = "DRUG"
    TREATMENT = "TREATMENT"
    PROCEDURE = "PROCEDURE"
    LAB_VALUE = "LAB_VALUE"
    VITAL_SIGN = "VITAL_SIGN"
    ANATOMY = "ANATOMY"
    DURATION = "DURATION"
    FREQUENCY = "FREQUENCY"
    DOSAGE = "DOSAGE"
    OTHER = "OTHER"


class Department(str, enum.Enum):
    """Medical departments"""
    EMERGENCY = "EMERGENCY"
    GENERAL = "GENERAL"
    PEDIATRICS = "PEDIATRICS"
    OBSTETRICS = "OBSTETRICS"
    SURGERY = "SURGERY"
    INTERNAL = "INTERNAL"
    CARDIOLOGY = "CARDIOLOGY"
    NEUROLOGY = "NEUROLOGY"
    ORTHOPEDICS = "ORTHOPEDICS"
    PSYCHIATRY = "PSYCHIATRY"
    INFECTIOUS = "INFECTIOUS"
    OTHER = "OTHER"


class Patient(Base):
    """Patient information"""
    __tablename__ = "patients"

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(String(100), unique=True, index=True,
                        nullable=False)

    name = Column(String(200))
    age = Column(Integer)
    gender = Column(String(20))
    phone = Column(String(50))
    address = Column(Text)
    blood_group = Column(String(10))
    allergies = Column(JSON)  # List of known allergies
    medical_history = Column(JSON)  # Chronic conditions, past surgeries
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, onupdate=func.now())

    # Relationships
    medical_records = relationship("MedicalRecord", back_populates="patient")

    def __repr__(self):
        return f"<Patient(id={self.patient_id}, name={self.name})>"


class MedicalRecord(Base):
    """Medical records/clinical notes"""
    __tablename__ = "medical_records"

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(String(100), ForeignKey(
        "patients.patient_id"), index=True)
    text = Column(Text, nullable=False)  # Original text
    cleaned_text = Column(Text)  # Cleaned/processed text
    summary = Column(Text)  # AI-generated summary
    urgency = Column(String(50))  # Urgency level
    department = Column(String(50))  # Assigned department
    created_by = Column(String(100))  # Doctor/API key that created
    created_at = Column(DateTime, server_default=func.now(), index=True)
    updated_at = Column(DateTime, onupdate=func.now())

    # Metadata
    source = Column(String(50))  # API, Manual, Import
    language = Column(String(10), default="en")
    record_metadata = Column(JSON)  # Additional metadata

    # Relationships
    patient = relationship("Patient", back_populates="medical_records")
    entities = relationship(
        "ExtractedEntity", back_populates="medical_record", cascade="all, delete-orphan")
    classifications = relationship(
        "Classification", back_populates="medical_record", cascade="all, delete-orphan")

    # Indexes for performance
    __table_args__ = (
        Index('idx_patient_created', 'patient_id', 'created_at'),
        Index('idx_urgency_created', 'urgency', 'created_at'),
    )

    def __repr__(self):
        return f"<MedicalRecord(id={self.id}, patient={self.patient_id})>"

    def to_dict(self):
        """Convert to dictionary for API responses"""
        return {
            'id': self.id,
            'patient_id': self.patient_id,
            'text': self.text,
            'urgency': self.urgency,
            'department': self.department,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'entities': [e.to_dict() for e in self.entities] if self.entities else []
        }


class ExtractedEntity(Base):
    """Extracted medical entities from text"""
    __tablename__ = "extracted_entities"

    id = Column(Integer, primary_key=True, index=True)
    medical_record_id = Column(Integer, ForeignKey(
        "medical_records.id"), index=True)
    entity_type = Column(String(50), index=True)  # SYMPTOM, CONDITION, etc.
    text = Column(String(500), index=True)  # The actual entity text
    normalized_text = Column(String(500))  # Normalized/standardized form
    confidence = Column(Float, default=1.0)
    start_pos = Column(Integer)  # Start position in original text
    end_pos = Column(Integer)  # End position in original text
    entity_metadata = Column(JSON)  # Additional entity info
    created_at = Column(DateTime, server_default=func.now())

    # Relationships
    medical_record = relationship("MedicalRecord", back_populates="entities")

    # Indexes
    __table_args__ = (
        Index('idx_entity_type_text', 'entity_type', 'text'),
        Index('idx_record_type', 'medical_record_id', 'entity_type'),
    )

    def __repr__(self):
        return f"<Entity(type={self.entity_type}, text={self.text})>"

    def to_dict(self):
        return {
            'type': self.entity_type,
            'text': self.text,
            'confidence': self.confidence
        }


class Classification(Base):
    """Clinical classification/triage results"""
    __tablename__ = "classifications"

    id = Column(Integer, primary_key=True, index=True)
    medical_record_id = Column(Integer, ForeignKey(
        "medical_records.id"), index=True)
    urgency = Column(String(50))  # EMERGENCY, URGENT, etc.
    department = Column(String(50))  # Recommended department
    confidence = Column(Float)
    risk_factors = Column(JSON)  # List of identified risk factors
    red_flags = Column(JSON)  # Critical symptoms
    recommendations = Column(JSON)  # Action recommendations
    created_at = Column(DateTime, server_default=func.now())

    # Relationships
    medical_record = relationship(
        "MedicalRecord", back_populates="classifications")

    def __repr__(self):
        return f"<Classification(urgency={self.urgency}, dept={self.department})>"


class LLMCache(Base):
    """Cache for LLM responses to save API costs"""
    __tablename__ = "llm_cache"

    id = Column(Integer, primary_key=True, index=True)
    prompt = Column(Text, index=True)
    prompt_hash = Column(String(64), index=True)
    response = Column(JSON)
    model_name = Column(String(50))
    prompt_tokens = Column(Integer)
    completion_tokens = Column(Integer)
    total_tokens = Column(Integer)
    cost_usd = Column(Float)
    created_at = Column(DateTime, server_default=func.now(), index=True)
    expires_at = Column(DateTime)

    __table_args__ = (
        Index('idx_prompt_created', 'prompt_hash', 'created_at'),
        UniqueConstraint('prompt_hash', 'model_name', name='uq_prompt_model'),
    )

    def __repr__(self):
        return f"<LLMCache(id={self.id}, model={self.model_name})>"


class APIUsage(Base):
    """Track API usage for billing and monitoring"""
    __tablename__ = "api_usage"

    id = Column(Integer, primary_key=True, index=True)
    api_key = Column(String(100), index=True)
    endpoint = Column(String(200))
    method = Column(String(10))
    ip_address = Column(String(50))
    status_code = Column(Integer)
    response_time_ms = Column(Float)
    request_body_size = Column(Integer)
    response_body_size = Column(Integer)
    error_message = Column(Text)
    created_at = Column(DateTime, server_default=func.now(), index=True)

    __table_args__ = (
        Index('idx_apikey_created', 'api_key', 'created_at'),
        Index('idx_endpoint_created', 'endpoint', 'created_at'),
    )

    def __repr__(self):
        return f"<APIUsage(key={self.api_key}, endpoint={self.endpoint})>"

# =====================================================
# Supporting Models
# =====================================================


class DiagnosticCode(Base):
    """ICD-10/11 diagnostic codes"""
    __tablename__ = "diagnostic_codes"

    id = Column(Integer, primary_key=True, index=True)
    code = Column(String(20), unique=True, index=True)
    description = Column(Text)
    category = Column(String(100))
    is_nigerian_endemic = Column(Boolean, default=False)
    created_at = Column(DateTime, server_default=func.now())

    def __repr__(self):
        return f"<DiagnosticCode(code={self.code})>"


class Medication(Base):
    """Medication database with Nigerian availability"""
    __tablename__ = "medications"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), index=True)
    generic_name = Column(String(200))
    brand_names = Column(JSON)  # List of brand names
    dosage_forms = Column(JSON)  # Tablet, syrup, injection
    nafdac_registered = Column(Boolean, default=False)
    locally_manufactured = Column(Boolean, default=False)
    average_cost_ngn = Column(Float)  # Average cost in Naira
    availability = Column(String(50))  # High, Medium, Low
    contraindications = Column(JSON)
    side_effects = Column(JSON)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, onupdate=func.now())

    def __repr__(self):
        return f"<Medication(name={self.name})>"


class HealthFacility(Base):
    """Nigerian health facilities directory"""
    __tablename__ = "health_facilities"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), index=True)
    facility_type = Column(String(100))
    state = Column(String(50))
    lga = Column(String(100))
    address = Column(Text)
    phone = Column(String(50))
    services = Column(JSON)
    specialties = Column(JSON)
    ownership = Column(String(50))
    latitude = Column(Float)
    longitude = Column(Float)
    created_at = Column(DateTime, server_default=func.now())

    def __repr__(self):
        return f"<HealthFacility(name={self.name}, state={self.state})>"


class DiseaseOutbreak(Base):
    """Track disease outbreaks for public health"""
    __tablename__ = "disease_outbreaks"

    id = Column(Integer, primary_key=True, index=True)
    disease = Column(String(100), index=True)
    state = Column(String(50))
    lga = Column(String(100))
    cases_reported = Column(Integer)
    deaths_reported = Column(Integer)
    start_date = Column(DateTime)
    end_date = Column(DateTime)
    status = Column(String(50))
    response_measures = Column(JSON)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, onupdate=func.now())

    def __repr__(self):
        return f"<Outbreak(disease={self.disease}, state={self.state})>"

# =====================================================
# Analytics/Reporting Tables
# =====================================================


class AnalyticsSnapshot(Base):
    """Daily analytics snapshots for reporting"""
    __tablename__ = "analytics_snapshots"

    id = Column(Integer, primary_key=True, index=True)
    snapshot_date = Column(DateTime, index=True)
    total_records = Column(Integer)
    total_patients = Column(Integer)
    urgent_cases = Column(Integer)
    top_conditions = Column(JSON)
    top_medications = Column(JSON)
    top_symptoms = Column(JSON)
    api_calls = Column(Integer)
    llm_calls = Column(Integer)
    cache_hits = Column(Integer)
    total_cost_usd = Column(Float)
    created_at = Column(DateTime, server_default=func.now())

    def __repr__(self):
        return f"<Snapshot(date={self.snapshot_date})>"
