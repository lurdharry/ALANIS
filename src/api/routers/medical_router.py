# =====================================================
# UPDATED: src/api/routers/medical_router.py
# Now with Database Integration!
# =====================================================
"""
Medical Router with Database Integration
=========================================
All endpoints now save to and query from database.
"""

from database.models import Base
from database import init_db, engine
import os
import sys
from database import init_db
from typing import Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, status, Query, Body
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
import logging

from api.dependencies import (
    get_medical_service,
    validate_text_input,
    validate_patient_age
)
from api.services import MedicalService
from database import get_db, crud
from database.models import UrgencyEnum

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/medical",
    tags=["medical"],
)

# =====================================================
# UPDATED ENDPOINTS WITH DATABASE
# =====================================================


@router.post("/process", summary="Process Medical Text (Saves to DB)")
async def process_medical_text(
    request: ProcessTextRequest,
    service: MedicalService = Depends(get_medical_service),
    db: Session = Depends(get_db)  # 👈 Added database session
):
    """
    Process medical text and SAVE TO DATABASE.

    What gets saved:
    - Medical record with original and cleaned text
    - All extracted entities
    - Classification results
    - Cached LLM responses (if AI enabled)
    """
    try:
        logger.info(f"Processing text (length: {len(request.text)})")

        # Validate input
        validated_text = validate_text_input(request.text)

        # Process through pipeline
        result = service.process_clinical_text(
            text=validated_text,
            enable_ai=request.enable_ai,
            extract_sections=request.extract_sections
        )

        # ===== SAVE TO DATABASE =====

        # 1. Create medical record
        medical_record = crud.MedicalRecordCRUD.create(
            db=db,
            text=validated_text,
            cleaned_text=result.cleaned_text,
            urgency=result.urgency,
            department=result.department,
            patient_id=request.patient_id,  # If provided
            created_by=request.api_key  # Track who created
        )

        # 2. Save extracted entities
        if result.entities:
            crud.EntityCRUD.bulk_create(
                db=db,
                medical_record_id=medical_record.id,
                entities=result.entities
            )

        # 3. Save classification
        crud.ClassificationCRUD.create(
            db=db,
            medical_record_id=medical_record.id,
            urgency=result.urgency,
            department=result.department,
            confidence=result.confidence_score,
            risk_factors=result.risk_factors,
            red_flags=result.red_flags
        )

        # 4. Log API usage
        crud.APIUsageCRUD.log_request(
            db=db,
            endpoint="/medical/process",
            method="POST",
            ip_address=request.client_ip,
            status_code=200,
            response_time_ms=result.processing_time_ms,
            api_key=request.api_key
        )

        # Add database ID to response
        response = result.to_dict()
        response['record_id'] = medical_record.id

        return response

    except Exception as e:
        logger.error(f"Processing failed: {e}")

        # Log failed request
        crud.APIUsageCRUD.log_request(
            db=db,
            endpoint="/medical/process",
            method="POST",
            ip_address=request.client_ip,
            status_code=500,
            error_message=str(e)
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Processing failed: {str(e)}"
        )


@router.post("/diagnose", summary="AI Diagnosis (With Caching)")
async def suggest_diagnosis(
    request: DiagnosisRequest,
    service: MedicalService = Depends(get_medical_service),
    db: Session = Depends(get_db)  # 👈 Added database
):
    """
    AI-powered diagnosis with RESPONSE CACHING.

    - Checks cache first (FREE!)
    - Only calls LLM if not cached (costs money)
    - Saves response for future use
    """
    if not service.medical_llm:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI service not configured"
        )

    try:
        # Build prompt
        prompt = f"Diagnose based on symptoms: {', '.join(request.symptoms)}"
        if request.history:
            prompt += f"\nHistory: {request.history}"

        # ===== CHECK CACHE FIRST =====
        cached_response = crud.LLMCacheCRUD.get_cached_response(
            db=db,
            prompt=prompt,
            max_age_hours=24  # Use cached responses from last 24 hours
        )

        if cached_response:
            logger.info("Using cached LLM response (saved API call!)")
            return {
                "diagnosis": cached_response,
                "source": "cache",
                "cost_saved": "$0.03"
            }

        # ===== NO CACHE - CALL LLM =====
        logger.info("No cache found, calling LLM API...")
        diagnosis = service.medical_llm.suggest_diagnosis(
            symptoms=request.symptoms,
            history=request.history,
            vitals=request.vitals
        )

        # ===== SAVE TO CACHE =====
        crud.LLMCacheCRUD.save_response(
            db=db,
            prompt=prompt,
            response=diagnosis.to_dict(),
            model_name=service.medical_llm.model,
            tokens={
                'prompt_tokens': 150,  # Get from actual response
                'completion_tokens': 200,
                'total_tokens': 350
            }
        )

        return {
            "diagnosis": diagnosis.to_dict(),
            "source": "llm_api",
            "cached_for_future": True
        }

    except Exception as e:
        logger.error(f"AI diagnosis failed: {e}")
        raise


@router.get("/patient/{patient_id}/history", summary="Get Patient History")
async def get_patient_history(
    patient_id: str,
    limit: int = Query(10, le=100),
    db: Session = Depends(get_db)
):
    """
    Get patient's medical history from database.

    Returns:
    - Previous medical records
    - Extracted conditions and medications
    - Classification history
    """
    records = crud.MedicalRecordCRUD.get_by_patient(
        db=db,
        patient_id=patient_id,
        limit=limit
    )

    if not records:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No records found for patient {patient_id}"
        )

    return {
        "patient_id": patient_id,
        "record_count": len(records),
        "records": [
            {
                "id": r.id,
                "date": r.created_at.isoformat(),
                "urgency": r.urgency.value if r.urgency else None,
                "department": r.department,
                "summary": r.summary,
                "entity_count": len(r.entities),
                # First 5 entities
                "entities": [e.to_dict() for e in r.entities[:5]]
            }
            for r in records
        ]
    }


@router.get("/record/{record_id}", summary="Get Specific Medical Record")
async def get_medical_record(
    record_id: int,
    db: Session = Depends(get_db)
):
    """
    Retrieve a specific medical record with all details.
    """
    record = crud.MedicalRecordCRUD.get_by_id(db, record_id)

    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Medical record {record_id} not found"
        )

    return {
        "record": record.to_dict(),
        "entities": [e.to_dict() for e in record.entities],
        "classifications": [c.to_dict() for c in record.classifications]
    }


# =====================================================
# ANALYTICS ENDPOINTS (New!)
# =====================================================

@router.get("/analytics/overview", summary="Analytics Overview")
async def get_analytics_overview(
    days: int = Query(7, ge=1, le=90),
    db: Session = Depends(get_db)
):
    """
    Get analytics overview for the specified period.
    """
    # Get various metrics
    total_records = crud.MedicalRecordCRUD.count_recent(db, days)
    urgent_cases = crud.MedicalRecordCRUD.get_urgent_cases(db, days * 24)
    top_conditions = crud.EntityCRUD.get_disease_trends(db, days)
    top_medications = crud.EntityCRUD.get_common_medications(db, days, 10)
    llm_cost = crud.LLMCacheCRUD.get_total_cost(db, days)

    return {
        "period_days": days,
        "metrics": {
            "total_records_processed": total_records,
            "urgent_cases": len(urgent_cases),
            "unique_conditions": len(top_conditions),
            "llm_api_cost_usd": round(llm_cost, 2)
        },
        "top_conditions": dict(list(top_conditions.items())[:10]),
        "top_medications": [
            {"name": med, "count": count}
            for med, count in top_medications
        ],
        "recent_urgent_cases": [
            {
                "id": case.id,
                "urgency": case.urgency.value,
                "department": case.department,
                "created_at": case.created_at.isoformat()
            }
            for case in urgent_cases[:5]
        ]
    }


@router.get("/analytics/disease-trends", summary="Disease Trends")
async def get_disease_trends(
    days: int = Query(30, ge=1, le=365),
    db: Session = Depends(get_db)
):
    """
    Track disease trends over time.
    Useful for public health monitoring.
    """
    trends = crud.EntityCRUD.get_disease_trends(db, days)

    # Sort by count
    sorted_trends = sorted(trends.items(), key=lambda x: x[1], reverse=True)

    return {
        "period_days": days,
        "total_cases": sum(trends.values()),
        "unique_conditions": len(trends),
        "trends": [
            {
                "condition": condition,
                "count": count,
                "percentage": round(count / sum(trends.values()) * 100, 2)
            }
            for condition, count in sorted_trends
        ]
    }


@router.get("/analytics/medication-usage", summary="Medication Usage")
async def get_medication_usage(
    days: int = Query(30, ge=1, le=365),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db)
):
    """
    Track medication prescribing patterns.
    """
    medications = crud.EntityCRUD.get_common_medications(db, days, limit)

    return {
        "period_days": days,
        "medications": [
            {
                "name": med,
                "prescriptions": count,
                "rank": idx + 1
            }
            for idx, (med, count) in enumerate(medications)
        ]
    }


@router.get("/analytics/api-usage", summary="API Usage Statistics")
async def get_api_usage(
    api_key: str = Query(..., description="API key to check usage for"),
    hours: int = Query(24, ge=1, le=720),
    db: Session = Depends(get_db)
):
    """
    Get API usage statistics for billing/monitoring.
    """
    stats = crud.APIUsageCRUD.get_usage_stats(db, api_key, hours)

    # Get endpoint breakdown
    endpoint_stats = crud.APIUsageCRUD.get_endpoint_breakdown(
        db, api_key, hours)

    return {
        "api_key": api_key,
        "period_hours": hours,
        "total_requests": stats['total_requests'],
        "avg_response_time_ms": round(stats['avg_response_time_ms'], 2),
        "endpoints": endpoint_stats
    }


@router.get("/analytics/cache-performance", summary="Cache Performance")
async def get_cache_performance(
    days: int = Query(7, ge=1, le=30),
    db: Session = Depends(get_db)
):
    """
    Monitor LLM cache performance and cost savings.
    """
    cache_stats = crud.LLMCacheCRUD.get_cache_statistics(db, days)

    return {
        "period_days": days,
        "total_llm_calls": cache_stats['total_calls'],
        "cache_hits": cache_stats['cache_hits'],
        "cache_hit_rate": round(cache_stats['hit_rate'] * 100, 2),
        "total_cost_usd": round(cache_stats['total_cost'], 2),
        # Assuming $0.03 per call
        "cost_saved_usd": round(cache_stats['cache_hits'] * 0.03, 2),
        "message": f"Cache saved ${cache_stats['cache_hits'] * 0.03:.2f} in the last {days} days!"
    }


# =====================================================
# UPDATED: src/api/dependencies.py
# Add database session to service creation
# =====================================================
"""
Update the get_medical_service function to include database:
"""


def get_medical_service_with_db(
    text_cleaner: MedicalTextCleaner = Depends(get_text_cleaner),
    entity_extractor: MedicalEntityExtractor = Depends(get_entity_extractor),
    classifier: ClinicalClassifier = Depends(get_classifier),
    llm: Optional[MedicalLLM] = Depends(get_medical_llm),
    db: Session = Depends(get_db)  # 👈 Add database session
) -> MedicalService:
    """
    Get medical service with database connection.
    """
    service = MedicalService(
        text_cleaner=text_cleaner,
        entity_extractor=entity_extractor,
        classifier=classifier,
        medical_llm=llm
    )
    service.db = db  # Attach database session
    return service


# =====================================================
# Initialize Database on Startup
# Add to src/api/main.py
# =====================================================
"""
Add database initialization to the lifespan event:
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle with database initialization"""

    # Startup
    logger.info("🚀 Starting Alanis Healthcare API...")

    # Initialize database tables
    logger.info("📊 Initializing database...")
    init_db()

    # Check dependencies health
    health = check_dependencies_health()
    for component, status in health.items():
        logger.info(f"  ✓ {component}: {status}")

    yield

    # Shutdown
    logger.info("🛑 Shutting down...")


# =====================================================
# Database Migration Script
# scripts/init_database.py
# =====================================================
"""
Script to initialize database tables
"""

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_tables():
    """Create all database tables"""
    logger.info("Creating database tables...")
    Base.metadata.create_all(bind=engine)
    logger.info("✓ Database tables created successfully!")


def drop_tables():
    """Drop all tables (careful!)"""
    response = input("⚠️  This will DELETE all data. Are you sure? (yes/no): ")
    if response.lower() == 'yes':
        logger.info("Dropping all tables...")
        Base.metadata.drop_all(bind=engine)
        logger.info("Tables dropped.")
    else:
        logger.info("Cancelled.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Database management')
    parser.add_argument('command', choices=['create', 'drop', 'recreate'])

    args = parser.parse_args()

    if args.command == 'create':
        create_tables()
    elif args.command == 'drop':
        drop_tables()
    elif args.command == 'recreate':
        drop_tables()
        create_tables()

# =====================================================
# Testing Database Integration
# =====================================================
"""
Test the database integration:

1. Initialize database:
   python scripts/init_database.py create

2. Start the API:
   uvicorn src.api.main:app --reload

3. Test processing with database save:
   curl -X POST http://localhost:8000/api/v1/medical/process \
     -H "Content-Type: application/json" \
     -d '{"text": "Patient has malaria, prescribed coartem"}'

4. Check analytics:
   curl http://localhost:8000/api/v1/medical/analytics/overview?days=7

5. Check cache performance:
   curl http://localhost:8000/api/v1/medical/analytics/cache-performance
"""
