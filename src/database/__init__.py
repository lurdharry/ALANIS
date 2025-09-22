# =====================================================
# src/database/__init__.py
# =====================================================
"""
Database Package for Alanis Healthcare System
==============================================
Handles all database operations and models.
"""

from . import models
import json
import hashlib
from datetime import datetime, timedelta
from typing import List, Optional, Dict
from sqlalchemy import func, and_
from sqlalchemy.orm import Session
from .database import Base
import enum
from datetime import datetime
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from sqlalchemy import (
    Column, String, Integer, Float, Text, DateTime,
    Boolean, JSON, ForeignKey, Index, Enum
)
from config.settings import settings
import logging
from typing import Generator
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import create_engine
from .models import *
from .database import get_db, engine, SessionLocal

__all__ = [
    "get_db",
    "engine",
    "SessionLocal",
    "MedicalRecord",
    "ExtractedEntity",
    "ClinicalClassification",
    "LLMResponse",
    "APIUsageLog"
]

# =====================================================
# src/database/database.py
# =====================================================
"""
Database Connection and Session Management
==========================================
"""


logger = logging.getLogger(__name__)

# Create database engine
engine = create_engine(
    settings.DATABASE_URL,
    pool_pre_ping=True,  # Verify connections before using
    pool_size=10,        # Number of connections to maintain
    max_overflow=20,     # Maximum overflow connections
    echo=settings.DEBUG  # Log SQL in debug mode
)

# Create session factory
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

# Base class for models
Base = declarative_base()


def get_db() -> Generator[Session, None, None]:
    """
    Dependency to get database session.
    Ensures session is closed after use.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """
    Initialize database tables.
    Run this on first deployment.
    """
    import database.models  # Import all models
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created")


# =====================================================
# src/database/models.py
# =====================================================
"""
SQLAlchemy Database Models
===========================
Defines all database tables for the system.
"""


# =====================================================
# ENUMS
# =====================================================


class UrgencyEnum(str, enum.Enum):
    CRITICAL = "critical"
    URGENT = "urgent"
    SEMI_URGENT = "semi_urgent"
    ROUTINE = "routine"


class EntityTypeEnum(str, enum.Enum):
    MEDICATION = "medication"
    CONDITION = "condition"
    SYMPTOM = "symptom"
    VITAL_SIGN = "vital_sign"
    LAB_TEST = "lab_test"
    DOSAGE = "dosage"

# =====================================================
# MODELS
# =====================================================


class MedicalRecord(Base):
    """
    Main table for processed medical records
    """
    __tablename__ = "medical_records"

    id = Column(Integer, primary_key=True, index=True)

    # Text content
    original_text = Column(Text, nullable=False)
    cleaned_text = Column(Text)
    summary = Column(Text)

    # Patient info (optional - be careful with PHI!)
    patient_id = Column(String(100), index=True)  # External patient ID
    patient_age = Column(Integer)
    patient_gender = Column(String(10))

    # Classification results
    urgency = Column(Enum(UrgencyEnum))
    department = Column(String(50))
    confidence_score = Column(Float)

    # Metadata
    processing_time_ms = Column(Float)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, onupdate=func.now())
    created_by = Column(String(100))  # User/API key that created this

    # Relationships
    entities = relationship(
        "ExtractedEntity", back_populates="medical_record", cascade="all, delete-orphan")
    classifications = relationship(
        "ClinicalClassification", back_populates="medical_record", cascade="all, delete-orphan")
    llm_responses = relationship(
        "LLMResponse", back_populates="medical_record", cascade="all, delete-orphan")

    # Indexes for common queries
    __table_args__ = (
        Index('idx_patient_date', 'patient_id', 'created_at'),
        Index('idx_urgency_date', 'urgency', 'created_at'),
    )

    def to_dict(self):
        """Convert to dictionary for API responses"""
        return {
            'id': self.id,
            'original_text': self.original_text,
            'cleaned_text': self.cleaned_text,
            'summary': self.summary,
            'urgency': self.urgency.value if self.urgency else None,
            'department': self.department,
            'confidence_score': self.confidence_score,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'entity_count': len(self.entities)
        }


class ExtractedEntity(Base):
    """
    Stores extracted medical entities
    """
    __tablename__ = "extracted_entities"

    id = Column(Integer, primary_key=True, index=True)

    # Link to medical record
    medical_record_id = Column(Integer, ForeignKey("medical_records.id"))
    medical_record = relationship("MedicalRecord", back_populates="entities")

    # Entity information
    entity_type = Column(Enum(EntityTypeEnum), nullable=False, index=True)
    text = Column(String(255), nullable=False, index=True)
    normalized_text = Column(String(255))

    # Position in original text
    start_pos = Column(Integer)
    end_pos = Column(Integer)

    # Additional attributes (JSON for flexibility)
    attributes = Column(JSON)  # e.g., {"dosage": "500mg", "frequency": "tid"}
    confidence = Column(Float, default=1.0)

    # Metadata
    created_at = Column(DateTime, server_default=func.now())

    # Indexes for analytics
    __table_args__ = (
        Index('idx_entity_type_text', 'entity_type', 'text'),
        Index('idx_entity_date', 'entity_type', 'created_at'),
    )

    def to_dict(self):
        return {
            'id': self.id,
            'type': self.entity_type.value,
            'text': self.text,
            'normalized': self.normalized_text,
            'position': [self.start_pos, self.end_pos],
            'attributes': self.attributes,
            'confidence': self.confidence
        }


class ClinicalClassification(Base):
    """
    Stores classification results
    """
    __tablename__ = "clinical_classifications"

    id = Column(Integer, primary_key=True, index=True)

    # Link to medical record
    medical_record_id = Column(Integer, ForeignKey("medical_records.id"))
    medical_record = relationship(
        "MedicalRecord", back_populates="classifications")

    # Classification results
    urgency = Column(Enum(UrgencyEnum), nullable=False, index=True)
    department = Column(String(50), nullable=False)
    confidence = Column(Float)

    # Risk factors and red flags (stored as JSON arrays)
    risk_factors = Column(JSON)  # ["pregnancy", "elderly", "diabetes"]
    red_flags = Column(JSON)     # ["severe_dehydration", "meningitis"]
    recommendations = Column(JSON)  # ["Immediate attention", "Monitor vitals"]

    # Metadata
    created_at = Column(DateTime, server_default=func.now())
    classifier_version = Column(String(20))  # Track model version

    def to_dict(self):
        return {
            'urgency': self.urgency.value,
            'department': self.department,
            'confidence': self.confidence,
            'risk_factors': self.risk_factors or [],
            'red_flags': self.red_flags or [],
            'recommendations': self.recommendations or []
        }


class LLMResponse(Base):
    """
    Cache LLM responses to avoid duplicate API calls
    """
    __tablename__ = "llm_responses"

    id = Column(Integer, primary_key=True, index=True)

    # Link to medical record (optional)
    medical_record_id = Column(Integer, ForeignKey(
        "medical_records.id"), nullable=True)
    medical_record = relationship(
        "MedicalRecord", back_populates="llm_responses")

    # Request information
    prompt_hash = Column(String(64), index=True)  # SHA256 hash of prompt
    prompt_type = Column(String(50))  # "diagnosis", "treatment", "summary"
    prompt_text = Column(Text)

    # Response
    response_text = Column(Text)
    model_name = Column(String(50))

    # Token usage (for cost tracking)
    prompt_tokens = Column(Integer)
    completion_tokens = Column(Integer)
    total_tokens = Column(Integer)
    estimated_cost = Column(Float)  # In USD

    # Metadata
    created_at = Column(DateTime, server_default=func.now())
    response_time_ms = Column(Float)

    # Index for cache lookups
    __table_args__ = (
        Index('idx_prompt_hash', 'prompt_hash'),
        Index('idx_created_at', 'created_at'),
    )


class APIUsageLog(Base):
    """
    Track API usage for analytics and rate limiting
    """
    __tablename__ = "api_usage_logs"

    id = Column(Integer, primary_key=True, index=True)

    # Request information
    endpoint = Column(String(100), nullable=False, index=True)
    method = Column(String(10), nullable=False)
    ip_address = Column(String(45))  # Supports IPv6
    user_agent = Column(String(255))
    api_key = Column(String(100), index=True)  # If using API key auth

    # Response information
    status_code = Column(Integer)
    response_time_ms = Column(Float)

    # Request/Response size
    request_size_bytes = Column(Integer)
    response_size_bytes = Column(Integer)

    # Error tracking
    error_message = Column(Text)

    # Timestamp
    created_at = Column(DateTime, server_default=func.now(), index=True)

    # Indexes for analytics
    __table_args__ = (
        Index('idx_api_key_date', 'api_key', 'created_at'),
        Index('idx_endpoint_date', 'endpoint', 'created_at'),
    )


class PatientRecord(Base):
    """
    Store patient information (with encryption for sensitive data)
    IMPORTANT: Implement encryption for PHI compliance!
    """
    __tablename__ = "patient_records"

    id = Column(Integer, primary_key=True, index=True)

    # Patient ID (external reference)
    external_patient_id = Column(String(100), unique=True, index=True)

    # Demographics (encrypted in production!)
    # In production, use libraries like sqlalchemy-utils EncryptedType
    age = Column(Integer)
    gender = Column(String(10))
    location = Column(String(100))  # City/State

    # Medical history summary (encrypted)
    chronic_conditions = Column(JSON)  # ["diabetes", "hypertension"]
    allergies = Column(JSON)          # ["penicillin", "peanuts"]
    current_medications = Column(JSON)  # ["metformin", "amlodipine"]

    # Metadata
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, onupdate=func.now())
    last_visit_date = Column(DateTime)

    # Privacy
    consent_given = Column(Boolean, default=False)
    data_retention_date = Column(DateTime)  # When to delete per privacy policy


# =====================================================
# src/database/crud.py
# =====================================================
"""
CRUD Operations for Database
=============================
Create, Read, Update, Delete operations for all models.
"""


class MedicalRecordCRUD:
    """CRUD operations for medical records"""

    @staticmethod
    def create(db: Session,
               text: str,
               cleaned_text: str,
               urgency: str = None,
               department: str = None,
               patient_id: str = None,
               created_by: str = None) -> models.MedicalRecord:
        """Create a new medical record"""

        record = models.MedicalRecord(
            original_text=text,
            cleaned_text=cleaned_text,
            urgency=urgency,
            department=department,
            patient_id=patient_id,
            created_by=created_by
        )

        db.add(record)
        db.commit()
        db.refresh(record)

        return record

    @staticmethod
    def get_by_id(db: Session, record_id: int) -> Optional[models.MedicalRecord]:
        """Get medical record by ID"""
        return db.query(models.MedicalRecord).filter(
            models.MedicalRecord.id == record_id
        ).first()

    @staticmethod
    def get_by_patient(db: Session,
                       patient_id: str,
                       limit: int = 10) -> List[models.MedicalRecord]:
        """Get medical records for a patient"""
        return db.query(models.MedicalRecord).filter(
            models.MedicalRecord.patient_id == patient_id
        ).order_by(models.MedicalRecord.created_at.desc()).limit(limit).all()

    @staticmethod
    def get_urgent_cases(db: Session,
                         hours: int = 24) -> List[models.MedicalRecord]:
        """Get urgent/critical cases from last N hours"""

        time_threshold = datetime.utcnow() - timedelta(hours=hours)

        return db.query(models.MedicalRecord).filter(
            and_(
                models.MedicalRecord.created_at >= time_threshold,
                models.MedicalRecord.urgency.in_(['critical', 'urgent'])
            )
        ).order_by(models.MedicalRecord.created_at.desc()).all()


class EntityCRUD:
    """CRUD operations for extracted entities"""

    @staticmethod
    def bulk_create(db: Session,
                    medical_record_id: int,
                    entities: List[Dict]) -> List[models.ExtractedEntity]:
        """Bulk create entities for a medical record"""

        entity_objects = []
        for entity in entities:
            entity_obj = models.ExtractedEntity(
                medical_record_id=medical_record_id,
                entity_type=entity['type'],
                text=entity['text'],
                normalized_text=entity.get('normalized'),
                start_pos=entity.get('start'),
                end_pos=entity.get('end'),
                attributes=entity.get('attributes'),
                confidence=entity.get('confidence', 1.0)
            )
            entity_objects.append(entity_obj)

        db.bulk_save_objects(entity_objects)
        db.commit()

        return entity_objects

    @staticmethod
    def get_common_medications(db: Session,
                               days: int = 30,
                               limit: int = 10) -> List[tuple]:
        """Get most common medications prescribed"""

        time_threshold = datetime.utcnow() - timedelta(days=days)

        result = db.query(
            models.ExtractedEntity.normalized_text,
            func.count(models.ExtractedEntity.id).label('count')
        ).filter(
            and_(
                models.ExtractedEntity.entity_type == 'medication',
                models.ExtractedEntity.created_at >= time_threshold
            )
        ).group_by(
            models.ExtractedEntity.normalized_text
        ).order_by(
            func.count(models.ExtractedEntity.id).desc()
        ).limit(limit).all()

        return result

    @staticmethod
    def get_disease_trends(db: Session,
                           days: int = 30) -> Dict[str, int]:
        """Get disease/condition trends"""

        time_threshold = datetime.utcnow() - timedelta(days=days)

        result = db.query(
            models.ExtractedEntity.normalized_text,
            func.count(models.ExtractedEntity.id).label('count')
        ).filter(
            and_(
                models.ExtractedEntity.entity_type == 'condition',
                models.ExtractedEntity.created_at >= time_threshold
            )
        ).group_by(
            models.ExtractedEntity.normalized_text
        ).all()

        return {condition: count for condition, count in result}


class LLMCacheCRUD:
    """CRUD operations for LLM response caching"""

    @staticmethod
    def get_cached_response(db: Session,
                            prompt: str,
                            max_age_hours: int = 24) -> Optional[str]:
        """Get cached LLM response if exists and not too old"""

        # Create hash of prompt for efficient lookup
        prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()

        time_threshold = datetime.utcnow() - timedelta(hours=max_age_hours)

        cached = db.query(models.LLMResponse).filter(
            and_(
                models.LLMResponse.prompt_hash == prompt_hash,
                models.LLMResponse.created_at >= time_threshold
            )
        ).first()

        return cached.response_text if cached else None

    @staticmethod
    def save_response(db: Session,
                      prompt: str,
                      response: str,
                      model_name: str,
                      tokens: Dict,
                      medical_record_id: int = None):
        """Save LLM response to cache"""

        prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()

        # Calculate estimated cost (OpenAI GPT-4 pricing example)
        cost_per_1k_prompt = 0.03
        cost_per_1k_completion = 0.06
        estimated_cost = (
            (tokens['prompt_tokens'] / 1000) * cost_per_1k_prompt +
            (tokens['completion_tokens'] / 1000) * cost_per_1k_completion
        )

        llm_response = models.LLMResponse(
            medical_record_id=medical_record_id,
            prompt_hash=prompt_hash,
            prompt_text=prompt,
            response_text=response,
            model_name=model_name,
            prompt_tokens=tokens['prompt_tokens'],
            completion_tokens=tokens['completion_tokens'],
            total_tokens=tokens['total_tokens'],
            estimated_cost=estimated_cost
        )

        db.add(llm_response)
        db.commit()

        return llm_response

    @staticmethod
    def get_total_cost(db: Session, days: int = 30) -> float:
        """Get total LLM cost for last N days"""

        time_threshold = datetime.utcnow() - timedelta(days=days)

        result = db.query(
            func.sum(models.LLMResponse.estimated_cost)
        ).filter(
            models.LLMResponse.created_at >= time_threshold
        ).scalar()

        return result or 0.0


class APIUsageCRUD:
    """CRUD operations for API usage tracking"""

    @staticmethod
    def log_request(db: Session,
                    endpoint: str,
                    method: str,
                    ip_address: str,
                    status_code: int,
                    response_time_ms: float,
                    api_key: str = None,
                    error_message: str = None):
        """Log an API request"""

        log = models.APIUsageLog(
            endpoint=endpoint,
            method=method,
            ip_address=ip_address,
            api_key=api_key,
            status_code=status_code,
            response_time_ms=response_time_ms,
            error_message=error_message
        )

        db.add(log)
        db.commit()

        return log

    @staticmethod
    def get_usage_stats(db: Session,
                        api_key: str,
                        hours: int = 24) -> Dict:
        """Get API usage statistics for an API key"""

        time_threshold = datetime.utcnow() - timedelta(hours=hours)

        query = db.query(models.APIUsageLog).filter(
            and_(
                models.APIUsageLog.api_key == api_key,
                models.APIUsageLog.created_at >= time_threshold
            )
        )

        total_requests = query.count()
        avg_response_time = db.query(
            func.avg(models.APIUsageLog.response_time_ms)
        ).filter(
            and_(
                models.APIUsageLog.api_key == api_key,
                models.APIUsageLog.created_at >= time_threshold
            )
        ).scalar()

        return {
            'total_requests': total_requests,
            'avg_response_time_ms': avg_response_time or 0,
            'time_window_hours': hours
        }


# =====================================================
# Update medical_service.py to save to database
# =====================================================
"""
Add this to medical_service.py process_clinical_text method:

from database import crud, get_db

def process_clinical_text(self, text: str, db: Session = None):
    # ... existing processing code ...
    
    # Save to database if session provided
    if db:
        # Create medical record
        record = crud.MedicalRecordCRUD.create(
            db=db,
            text=text,
            cleaned_text=cleaned_text,
            urgency=classification.urgency.value,
            department=classification.department.value
        )
        
        # Save entities
        crud.EntityCRUD.bulk_create(
            db=db,
            medical_record_id=record.id,
            entities=entities
        )
        
        # Check LLM cache before calling API
        if self.medical_llm:
            cached_response = crud.LLMCacheCRUD.get_cached_response(
                db=db,
                prompt=prompt_text
            )
            
            if cached_response:
                # Use cached response
                ai_response = cached_response
            else:
                # Call LLM and cache response
                ai_response = self.medical_llm.generate(prompt)
                crud.LLMCacheCRUD.save_response(
                    db=db,
                    prompt=prompt_text,
                    response=ai_response,
                    model_name=self.medical_llm.model,
                    tokens=usage_info
                )
"""

# =====================================================
# Add Analytics Endpoints to medical_router.py
# =====================================================
"""
from database import crud, get_db

@router.get("/analytics/medications")
async def get_top_medications(
    days: int = 30,
    limit: int = 10,
    db: Session = Depends(get_db)
):
    '''Get most commonly prescribed medications'''
    medications = crud.EntityCRUD.get_common_medications(db, days, limit)
    return {
        'medications': [
            {'name': med, 'count': count} 
            for med, count in medications
        ],
        'period_days': days
    }

@router.get("/analytics/diseases")
async def get_disease_trends(
    days: int = 30,
    db: Session = Depends(get_db)
):
    '''Get disease/condition trends'''
    trends = crud.EntityCRUD.get_disease_trends(db, days)
    return {
        'trends': trends,
        'period_days': days
    }

@router.get("/analytics/urgent-cases")
async def get_urgent_cases(
    hours: int = 24,
    db: Session = Depends(get_db)
):
    '''Get recent urgent/critical cases'''
    cases = crud.MedicalRecordCRUD.get_urgent_cases(db, hours)
    return {
        'cases': [case.to_dict() for case in cases],
        'count': len(cases),
        'period_hours': hours
    }

@router.get("/analytics/llm-costs")
async def get_llm_costs(
    days: int = 30,
    db: Session = Depends(get_db)
):
    '''Get LLM API costs'''
    total_cost = crud.LLMCacheCRUD.get_total_cost(db, days)
    return {
        'total_cost_usd': total_cost,
        'period_days': days
    }
"""
