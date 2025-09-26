"""
All database operations for medical records, entities, classifications,
LLM caching, and API usage tracking.
"""
import json
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import logging
from sqlalchemy.orm import Session
from sqlalchemy import func, desc, and_, or_
from sqlalchemy.exc import IntegrityError


from src.database.models import (
    MedicalRecord,
    ExtractedEntity,
    Classification,
    LLMCache,
    APIUsage,
    Patient
)


logger = logging.getLogger(__name__)

# =====================================================
# Medical Record CRUD
# =====================================================


class MedicalRecordCRUD:
    """CRUD operations for medical records"""

    @staticmethod
    def create(
        db: Session,
        text: str,
        cleaned_text: str,
        patient_id: Optional[str] = None,
        urgency: Optional[str] = None,
        department: Optional[str] = None,
        created_by: Optional[str] = None
    ) -> MedicalRecord:
        """Create a new medical record"""
        try:
            if patient_id:
                patient = db.query(Patient).filter_by(
                    patient_id=patient_id).first()
                if not patient:
                    patient = Patient(patient_id=patient_id)
                    db.add(patient)
                    db.commit()

            medical_record = MedicalRecord(
                text=text,
                cleaned_text=cleaned_text,
                patient_id=patient_id,
                urgency=urgency,
                department=department,
                created_by=created_by,
                created_at=datetime.utcnow()
            )
            db.add(medical_record)
            db.commit()
            db.refresh(medical_record)

            logger.info("Created medical record ID: %s", medical_record.id)
            return medical_record
        except IntegrityError as e:
            db.rollback()
            logger.error("Failed to create medical record: %s", e)
            raise

    @staticmethod
    def get_by_id(db: Session, record_id: int) -> Optional[MedicalRecord]:
        """Get medical record by ID"""
        return db.query(MedicalRecord).filter(
            MedicalRecord.id == record_id
        ).first()

    @staticmethod
    def get_by_patient(
        db: Session,
        patient_id: str,
        limit: int = 10
    ) -> List[MedicalRecord]:
        """Get medical records for a patient"""
        return db.query(MedicalRecord).filter(
            MedicalRecord.patient_id == patient_id
        ).order_by(
            desc(MedicalRecord.created_at)
        ).limit(limit).all()

    @staticmethod
    def count_recent(db: Session, days: int) -> int:
        """Count records created in the last N days"""
        cutoff_date = datetime.now(
            datetime.timezone.utc) - timedelta(days=days)
        return db.query(func.count(MedicalRecord.id)).filter(
            MedicalRecord.created_at >= cutoff_date
        ).scalar() or 0

    @staticmethod
    def get_urgent_cases(db: Session, hours: int = 24) -> List[MedicalRecord]:
        """Get urgent cases from the last N hours - critical for Nigerian emergency response"""
        cutoff_time = datetime.utcnow() - timedelta(hours=hours)
        return db.query(MedicalRecord).filter(
            and_(
                MedicalRecord.created_at >= cutoff_time,
                or_(
                    MedicalRecord.urgency == 'EMERGENCY',
                    MedicalRecord.urgency == 'URGENT',
                    MedicalRecord.urgency == 'critical',
                    MedicalRecord.urgency == 'urgent'
                )
            )
        ).order_by(
            desc(MedicalRecord.created_at)
        ).all()

# =====================================================
# Entity CRUD
# =====================================================


class EntityCRUD:
    """CRUD operations for extracted entities"""

    @staticmethod
    def bulk_create(
        db: Session,
        medical_record_id: int,
        entities: Dict[str, List]
    ) -> int:
        """Bulk create entities for a medical record"""
        created_count = 0

        TYPE_MAPPING = {
            'symptoms': 'SYMPTOM',
            'conditions': 'CONDITION',
            'medications': 'MEDICATION',
            'vital_signs': 'VITAL_SIGN',
            'lab_tests': 'LAB_TEST',
            'dosages': 'DOSAGE',
            'frequencies': 'FREQUENCY',
            'durations': 'DURATION'
        }

        for entity_type, items in entities.items():
            db_entity_type = TYPE_MAPPING.get(entity_type, entity_type.upper())

            for item in items:
                try:
                    entity = ExtractedEntity(
                        medical_record_id=medical_record_id,
                        entity_type=db_entity_type,
                        text=item.get('text', '') if isinstance(
                            item, dict) else str(item),
                        confidence=item.get('confidence', 1.0) if isinstance(
                            item, dict) else 1.0,
                        start_pos=item.get('start', 0) if isinstance(
                            item, dict) else 0,
                        end_pos=item.get('end', 0) if isinstance(
                            item, dict) else 0,
                        entity_metadata=item if isinstance(
                            item, dict) else {'value': item}
                    )
                    db.add(entity)
                    created_count += 1
                except (IntegrityError, ValueError, TypeError) as e:
                    logger.warning("Failed to create entity: %s", e)

        try:
            db.commit()
            logger.info(
                "Created %s entities for record %d", created_count, medical_record_id)
        except IntegrityError as e:
            db.rollback()
            logger.error("Failed to bulk create entities: %s", e)
            raise

        return created_count

    @staticmethod
    def get_disease_trends(db: Session, days: int) -> Dict[str, int]:
        """Get disease occurrence trends - essential for Nigerian public health monitoring"""
        cutoff_date = datetime.now(
            datetime.timezone.utc) - timedelta(days=days)

        # Query for conditions/diseases
        conditions = db.query(
            ExtractedEntity.text,
            func.count(ExtractedEntity.id).label('count')
        ).join(
            MedicalRecord
        ).filter(
            and_(
                MedicalRecord.created_at >= cutoff_date,
                or_(
                    ExtractedEntity.entity_type == 'CONDITIONS',
                    ExtractedEntity.entity_type == 'CONDITION',
                    ExtractedEntity.entity_type == 'DISEASE',
                    ExtractedEntity.entity_type == 'DIAGNOSIS'
                )
            )
        ).group_by(
            ExtractedEntity.text
        ).order_by(
            desc('count')
        ).all()

        return {"condition": count for condition, count in conditions}

    @staticmethod
    def get_common_medications(
        db: Session,
        days: int,
        limit: int = 20
    ) -> List[tuple]:
        """Get most commonly prescribed medications - tracks drug usage patterns in Nigeria"""
        cutoff_date = datetime.now(
            datetime.timezone.utc) - timedelta(days=days)

        medications = db.query(
            ExtractedEntity.text,
            func.count(ExtractedEntity.id).label('count')
        ).join(
            MedicalRecord
        ).filter(
            and_(
                MedicalRecord.created_at >= cutoff_date,
                or_(
                    ExtractedEntity.entity_type == 'MEDICATIONS',
                    ExtractedEntity.entity_type == 'MEDICATION',
                    ExtractedEntity.entity_type == 'DRUG',
                    ExtractedEntity.entity_type == 'TREATMENT'
                )
            )
        ).group_by(
            ExtractedEntity.text
        ).order_by(
            desc('count')
        ).limit(limit).all()

        return medications

    @staticmethod
    def count_condition(db: Session, condition: str, days: int) -> int:
        """Count occurrences of specific conditions - monitors endemic diseases like malaria, typhoid"""
        cutoff_date = datetime.now(
            datetime.timezone.utc) - timedelta(days=days)

        return db.query(func.count(ExtractedEntity.id)).join(
            MedicalRecord
        ).filter(
            and_(
                MedicalRecord.created_at >= cutoff_date,
                ExtractedEntity.text.ilike(f"%{condition}%"),
                or_(
                    ExtractedEntity.entity_type == 'CONDITIONS',
                    ExtractedEntity.entity_type == 'CONDITION',
                    ExtractedEntity.entity_type == 'DISEASE',
                    ExtractedEntity.entity_type == 'DIAGNOSIS'
                )
            )
        ).scalar() or 0

# =====================================================
# Classification CRUD
# =====================================================


class ClassificationCRUD:
    """CRUD operations for classifications"""

    @staticmethod
    def create(
        db: Session,
        medical_record_id: int,
        urgency: Optional[str] = None,
        department: Optional[str] = None,
        confidence: float = 0.0,
        risk_factors: List[str] = None,
        red_flags: List[str] = None
    ) -> Classification:
        """Create a classification for a medical record"""
        try:
            classification = Classification(
                medical_record_id=medical_record_id,
                urgency=urgency,
                department=department,
                confidence=confidence,
                risk_factors=json.dumps(risk_factors or []),
                red_flags=json.dumps(red_flags or []),
                created_at=datetime.utcnow()
            )
            db.add(classification)
            db.commit()
            db.refresh(classification)
            return classification
        except IntegrityError as e:
            db.rollback()
            logger.error("Failed to create classification: %s", e)
            raise

# =====================================================
# LLM Cache CRUD
# =====================================================


class LLMCacheCRUD:
    """CRUD operations for LLM response caching - saves costs for resource-constrained settings"""

    @staticmethod
    def get_cached_response(
        db: Session,
        prompt: str,
        max_age_hours: int = 24
    ) -> Optional[Dict]:
        """Get cached LLM response if available and not expired"""
        cutoff_time = datetime.utcnow() - timedelta(hours=max_age_hours)

        cache_entry = db.query(LLMCache).filter(
            and_(
                LLMCache.prompt == prompt,
                LLMCache.created_at >= cutoff_time
            )
        ).first()

        if cache_entry:
            logger.info("Cache hit for prompt (ID: %s)", cache_entry.id)
            return json.loads(cache_entry.response) if isinstance(cache_entry.response, str) else cache_entry.response

        return None

    @staticmethod
    def save_response(
        db: Session,
        prompt: str,
        response: Any,
        model_name: str = "gpt-4",
        tokens: Dict[str, int] = None
    ) -> LLMCache:
        """Save LLM response to cache"""
        try:
            cache_entry = LLMCache(
                prompt=prompt,
                response=json.dumps(response) if not isinstance(
                    response, str) else response,
                model_name=model_name,
                prompt_tokens=tokens.get('prompt_tokens', 0) if tokens else 0,
                completion_tokens=tokens.get(
                    'completion_tokens', 0) if tokens else 0,
                total_tokens=tokens.get('total_tokens', 0) if tokens else 0,
                created_at=datetime.utcnow()
            )
            db.add(cache_entry)
            db.commit()
            db.refresh(cache_entry)
            logger.info("Cached LLM response (ID: %s)", cache_entry.id)
            return cache_entry
        except IntegrityError as e:
            db.rollback()
            logger.error("Failed to cache LLM response: %s", e)
            raise

    @staticmethod
    def get_total_cost(db: Session, days: int) -> float:
        """Calculate total LLM API cost for the period"""
        cutoff_date = datetime.now(
            datetime.timezone.utc) - timedelta(days=days)

        # Approximate costs per token (GPT-4 pricing)
        PROMPT_TOKEN_COST = 0.03 / 1000  # $0.03 per 1K prompt tokens
        COMPLETION_TOKEN_COST = 0.06 / 1000  # $0.06 per 1K completion tokens

        result = db.query(
            func.sum(LLMCache.prompt_tokens).label('total_prompt'),
            func.sum(LLMCache.completion_tokens).label('total_completion')
        ).filter(
            LLMCache.created_at >= cutoff_date
        ).first()

        if result and result.total_prompt:
            total_cost = (
                (result.total_prompt * PROMPT_TOKEN_COST) +
                (result.total_completion * COMPLETION_TOKEN_COST)
            )
            return total_cost

        return 0.0

    @staticmethod
    def get_cache_statistics(db: Session, days: int) -> Dict[str, Any]:
        """Get comprehensive cache statistics"""
        cutoff_date = datetime.now(
            datetime.timezone.utc) - timedelta(days=days)

        # Total calls
        total_calls = db.query(func.count(LLMCache.id)).filter(
            LLMCache.created_at >= cutoff_date
        ).scalar() or 0

        # Get unique prompts to estimate cache hits
        unique_prompts = db.query(
            LLMCache.prompt,
            func.count(LLMCache.id).label('count')
        ).filter(
            LLMCache.created_at >= cutoff_date
        ).group_by(
            LLMCache.prompt
        ).having(
            func.count(LLMCache.id) > 1
        ).all()

        cache_hits = sum(count - 1 for _, count in unique_prompts)

        return {
            'total_calls': total_calls,
            'cache_hits': cache_hits,
            'hit_rate': cache_hits / total_calls if total_calls > 0 else 0,
            'total_cost': LLMCacheCRUD.get_total_cost(db, days)
        }

# =====================================================
# API Usage CRUD
# =====================================================


class APIUsageCRUD:
    """CRUD operations for API usage tracking"""

    @staticmethod
    def log_request(
        db: Session,
        endpoint: str,
        method: str,
        ip_address: str,
        status_code: int,
        response_time_ms: float = 0,
        api_key: Optional[str] = None,
        error_message: Optional[str] = None
    ) -> APIUsage:
        """Log an API request"""
        try:
            usage = APIUsage(
                endpoint=endpoint,
                method=method,
                ip_address=ip_address,
                api_key=api_key,
                status_code=status_code,
                response_time_ms=response_time_ms,
                error_message=error_message,
                created_at=datetime.utcnow()
            )
            db.add(usage)
            db.commit()
            return usage
        except Exception as e:
            logger.error("Failed to log API usage: %s", e)
            db.rollback()
            return None

    @staticmethod
    def get_usage_stats(
        db: Session,
        api_key: str,
        hours: int = 24
    ) -> Dict[str, Any]:
        """Get usage statistics for an API key"""
        cutoff_time = datetime.now(
            datetime.timezone.utc) - timedelta(hours=hours)

        stats = db.query(
            func.count(APIUsage.id).label('total_requests'),
            func.avg(APIUsage.response_time_ms).label('avg_response_time_ms')
        ).filter(
            and_(
                APIUsage.api_key == api_key,
                APIUsage.created_at >= cutoff_time
            )
        ).first()

        if stats:
            return {
                'total_requests': stats.total_requests or 0,
                'avg_response_time_ms': float(stats.avg_response_time_ms or 0)
            }

        return {}

    @staticmethod
    def get_endpoint_breakdown(
        db: Session,
        api_key: str,
        hours: int = 24
    ) -> List[Dict]:
        """Get usage breakdown by endpoint"""
        cutoff_time = datetime.now(
            datetime.timezone.utc) - timedelta(hours=hours)

        breakdown = db.query(
            APIUsage.endpoint,
            func.count(APIUsage.id).label('count'),
            func.avg(APIUsage.response_time_ms).label('avg_time')
        ).filter(
            and_(
                APIUsage.api_key == api_key,
                APIUsage.created_at >= cutoff_time
            )
        ).group_by(
            APIUsage.endpoint
        ).order_by(
            desc('count')
        ).all()

        return [
            {
                'endpoint': endpoint,
                'count': count,
                'avg_time': float(avg_time or 0)
            }
            for endpoint, count, avg_time in breakdown
        ]

    @staticmethod
    def get_hourly_distribution(
        db: Session,
        api_key: str,
        hours: int = 24
    ) -> List[Dict]:
        """Get hourly distribution of API calls"""
        cutoff_time = datetime.now(
            datetime.timezone.utc) - timedelta(hours=hours)

        hourly = db.query(
            func.date_trunc('hour', APIUsage.created_at).label('hour'),
            func.count(APIUsage.id).label('count')
        ).filter(
            and_(
                APIUsage.api_key == api_key,
                APIUsage.created_at >= cutoff_time
            )
        ).group_by(
            'hour'
        ).order_by(
            'hour'
        ).all()

        return [
            {
                'hour': hour.isoformat() if hour else None,
                'count': count
            }
            for hour, count in hourly
        ]

    @staticmethod
    def get_error_rate(db: Session, api_key: str, hours: int = 24) -> float:
        """Get error rate for an API key"""
        cutoff_time = datetime.now(
            datetime.timezone.utc) - timedelta(hours=hours)

        total = db.query(func.count(APIUsage.id)).filter(
            and_(
                APIUsage.api_key == api_key,
                APIUsage.created_at >= cutoff_time
            )
        ).scalar() or 0

        errors = db.query(func.count(APIUsage.id)).filter(
            and_(
                APIUsage.api_key == api_key,
                APIUsage.created_at >= cutoff_time,
                APIUsage.status_code >= 400
            )
        ).scalar() or 0

        return errors / total if total > 0 else 0

# =====================================================
# General Database Statistics
# =====================================================


def get_database_statistics(db: Session) -> Dict[str, Any]:
    """Get comprehensive database statistics for system monitoring"""

    # Record counts
    total_medical_records = db.query(
        func.count(MedicalRecord.id)).scalar() or 0
    total_entities = db.query(func.count(ExtractedEntity.id)).scalar() or 0
    total_cache_entries = db.query(func.count(LLMCache.id)).scalar() or 0

    # Unique patients
    total_patients = db.query(
        func.count(func.distinct(MedicalRecord.patient_id))
    ).filter(
        MedicalRecord.patient_id.isnot(None)
    ).scalar() or 0

    # Date ranges
    oldest_record = db.query(
        func.min(MedicalRecord.created_at)
    ).scalar()

    newest_record = db.query(
        func.max(MedicalRecord.created_at)
    ).scalar()

    # Entity breakdown
    entity_breakdown = {}
    entity_types = db.query(
        ExtractedEntity.entity_type,
        func.count(ExtractedEntity.id).label('count')
    ).group_by(
        ExtractedEntity.entity_type
    ).all()

    for entity_type, count in entity_types:
        entity_breakdown[entity_type] = count

    # Urgency distribution
    urgency_distribution = {}
    urgencies = db.query(
        MedicalRecord.urgency,
        func.count(MedicalRecord.id).label('count')
    ).filter(
        MedicalRecord.urgency.isnot(None)
    ).group_by(
        MedicalRecord.urgency
    ).all()

    for urgency, count in urgencies:
        urgency_distribution[urgency] = count

    return {
        'total_medical_records': total_medical_records,
        'total_entities': total_entities,
        'total_patients': total_patients,
        'total_cache_entries': total_cache_entries,
        'oldest_record': oldest_record.isoformat() if oldest_record else None,
        'newest_record': newest_record.isoformat() if newest_record else None,
        'entity_breakdown': entity_breakdown,
        'urgency_distribution': urgency_distribution
    }

# =====================================================
# Helper Functions for Router Compatibility
# =====================================================


def create_medical_record(db: Session, text: str, cleaned_text: str,
                          patient_id: str = None, urgency: str = None,
                          department: str = None, created_by: str = None) -> MedicalRecord:
    """Wrapper for creating medical record"""
    return MedicalRecordCRUD.create(db, text, cleaned_text, patient_id, urgency, department, created_by)


def bulk_create_entities(db: Session, medical_record_id: int, entities: Dict) -> int:
    """Wrapper for bulk creating entities"""
    return EntityCRUD.bulk_create(db, medical_record_id, entities)


def get_patient_records(db: Session, patient_id: str, limit: int = 10) -> List[MedicalRecord]:
    """Wrapper for getting patient records"""
    return MedicalRecordCRUD.get_by_patient(db, patient_id, limit)


def get_medical_record(db: Session, record_id: int) -> Optional[MedicalRecord]:
    """Wrapper for getting a medical record"""
    return MedicalRecordCRUD.get_by_id(db, record_id)


def get_record_entities(db: Session, record_id: int) -> List[dict]:
    """Get entities for a medical record"""
    entities = db.query(ExtractedEntity).filter(
        ExtractedEntity.medical_record_id == record_id
    ).all()

    return [
        {
            'text': e.text,
            'type': e.entity_type,
            'confidence': e.confidence
        }
        for e in entities
    ]


def count_records_in_period(db: Session, days: int) -> int:
    """Count records in a period"""
    return MedicalRecordCRUD.count_recent(db, days)


def count_urgent_cases(db: Session, days: int) -> int:
    """Count urgent cases"""
    cases = MedicalRecordCRUD.get_urgent_cases(db, hours=days*24)
    return len(cases)


def count_condition(db: Session, condition: str, days: int) -> int:
    """Count specific condition occurrences"""
    return EntityCRUD.count_condition(db, condition, days)


def get_cached_llm_response(db: Session, prompt: str) -> Optional[Dict]:
    """Get cached LLM response"""
    return LLMCacheCRUD.get_cached_response(db, prompt)


def cache_llm_response(db: Session, prompt: str, response: Any, model: str = "gpt-4") -> None:
    """Cache LLM response"""
    LLMCacheCRUD.save_response(db, prompt, response, model)


def get_cache_stats(db: Session, days: int) -> Dict[str, Any]:
    """Get cache statistics"""
    return LLMCacheCRUD.get_cache_statistics(db, days)
