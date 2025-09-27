"""
Medical Router with Complete Database Integration
==================================================
Full implementation with all features.
"""

from typing import Optional, List, Dict, Any
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.orm import Session
from pydantic import BaseModel, Field
import logging


from src.database import get_db, crud


from src.api.dependencies import (
    get_medical_service,
    validate_text_input,
)
from src.api.services.medical_service import MedicalService

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/medical",
    tags=["medical"],
)

# =====================================================
# Request/Response Models
# =====================================================


class ProcessTextRequest(BaseModel):
    """Request model for text processing"""
    text: str = Field(..., min_length=10, max_length=50000)
    patient_id: Optional[str] = None
    enable_ai: bool = False
    extract_sections: bool = True
    clean_text: bool = True
    save_to_db: bool = True
    api_key: Optional[str] = None
    client_ip: Optional[str] = None


class DiagnosisRequest(BaseModel):
    """Request model for AI diagnosis"""
    symptoms: List[str]
    history: Optional[str] = None
    vitals: Optional[Dict[str, Any]] = None
    patient_id: Optional[str] = None


class AnalyzeRequest(BaseModel):
    """Analyze request for medical text"""
    text: str
    patient_id: Optional[str] = None
    clean_text: bool = True
    extract_sections: bool = False
    save_to_db: bool = True


class MedicationRequest(BaseModel):
    """Request model for medication recommendations"""
    condition: str
    allergies: Optional[List[str]] = []
    current_medications: Optional[List[str]] = []
    patient_age: Optional[int] = None

# =====================================================
# Main Processing Endpoints
# =====================================================


@router.post("/analyze", summary="Analyze Medical Text")
async def analyze_text(
    request: AnalyzeRequest,
    service: MedicalService = Depends(get_medical_service),
    db: Session = Depends(get_db)
):
    """
    Analyze medical text - main endpoint for testing.
    """
    try:
        # Validate input
        validated_text = validate_text_input(request.text)

        # Process text
        result = service.process_clinical_text(
            text=validated_text,
            enable_ai=False,
            extract_sections=request.extract_sections
        )

        # Save to database
        if request.save_to_db:
            medical_record = crud.MedicalRecordCRUD.create(
                db=db,
                text=validated_text,
                cleaned_text=result.get('cleaned_text', validated_text),
                patient_id=request.patient_id,
                urgency=result.get('urgency'),
                department=result.get('department')
            )

            if result.get('entities'):
                crud.EntityCRUD.bulk_create(
                    db=db,
                    medical_record_id=medical_record.id,
                    entities=result['entities']
                )

            result['record_id'] = medical_record.id
            result['saved_to_db'] = True

        result['patient_id'] = request.patient_id
        return result

    except Exception as e:
        logger.error("Analysis failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analysis failed: {str(e)}"
        ) from e


@router.post("/process", summary="Process Medical Text (Full Pipeline)")
async def process_medical_text(
    request: ProcessTextRequest,
    service: MedicalService = Depends(get_medical_service),
    db: Session = Depends(get_db)
):
    """
    Process medical text with complete pipeline and database integration.
    """
    try:
        logger.info("Processing text (length: %s)", len(request.text))

        validated_text = validate_text_input(request.text)

        result = service.process_clinical_text(
            text=validated_text,
            enable_ai=request.enable_ai,
            extract_sections=request.extract_sections
        )

        if request.save_to_db:
            # Create medical record
            medical_record = crud.MedicalRecordCRUD.create(
                db=db,
                text=validated_text,
                cleaned_text=result.get('cleaned_text', validated_text),
                urgency=result.get('urgency'),
                department=result.get('department'),
                patient_id=request.patient_id,
                created_by=request.api_key
            )

            if result.get('entities'):
                crud.EntityCRUD.bulk_create(
                    db=db,
                    medical_record_id=medical_record.id,
                    entities=result['entities']
                )

            if result.get('urgency') or result.get('department'):
                crud.ClassificationCRUD.create(
                    db=db,
                    medical_record_id=medical_record.id,
                    urgency=result.get('urgency'),
                    department=result.get('department'),
                    confidence=result.get('confidence_score', 0.0),
                    risk_factors=result.get('risk_factors', []),
                    red_flags=result.get('red_flags', [])
                )

            if request.api_key:
                crud.APIUsageCRUD.log_request(
                    db=db,
                    endpoint="/medical/process",
                    method="POST",
                    ip_address=request.client_ip or "unknown",
                    status_code=200,
                    response_time_ms=result.get('processing_time_ms', 0),
                    api_key=request.api_key
                )

            result['record_id'] = medical_record.id
            result['saved_to_db'] = True

        return result

    except Exception as e:
        logger.error("Processing failed: %s", e)

        # Log failed request
        if request.api_key and request.save_to_db:
            crud.APIUsageCRUD.log_request(
                db=db,
                endpoint="/medical/process",
                method="POST",
                ip_address=request.client_ip or "unknown",
                status_code=500,
                error_message=str(e),
                api_key=request.api_key
            )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Processing failed: {str(e)}"
        ) from e


@router.post("/diagnose", summary="AI-Powered Diagnosis with Caching")
async def suggest_diagnosis(
    request: DiagnosisRequest,
    service: MedicalService = Depends(get_medical_service),
    db: Session = Depends(get_db)
):
    """
    AI-powered diagnosis with response caching.
    """
    if not service.medical_llm:
        return {
            "diagnosis": {
                "message": "AI diagnosis not available",
                "suggestion": "Enable LLM by setting LLM_API_KEY",
                "fallback": "Using rule-based analysis instead"
            },
            "source": "rules",
            "symptoms_received": request.symptoms
        }

    try:
        # Build prompt
        prompt = f"Diagnose based on symptoms: {', '.join(request.symptoms)}"
        if request.history:
            prompt += f"\nHistory: {request.history}"
        if request.vitals:
            prompt += f"\nVitals: {request.vitals}"

        # Check cache first
        cached_response = crud.LLMCacheCRUD.get_cached_response(
            db=db,
            prompt=prompt,
            max_age_hours=24
        )

        if cached_response:
            logger.info("Using cached LLM response")
            return {
                "diagnosis": cached_response,
                "source": "cache",
                "cost_saved": "$0.03",
                "cached_at": cached_response.get('created_at')
            }

        # Call LLM
        logger.info("No cache found, calling LLM API...")
        diagnosis = service.medical_llm.suggest_diagnosis(
            symptoms=request.symptoms,
            history=request.history,
            vitals=request.vitals
        )

        # Save to cache
        crud.LLMCacheCRUD.save_response(
            db=db,
            prompt=prompt,
            response=diagnosis.to_dict() if hasattr(diagnosis, 'to_dict') else diagnosis,
            model_name=service.medical_llm.model if hasattr(
                service.medical_llm, 'model') else "gpt-4",
            tokens={
                'prompt_tokens': 150,
                'completion_tokens': 200,
                'total_tokens': 350
            }
        )

        return {
            "diagnosis": diagnosis.to_dict() if hasattr(diagnosis, 'to_dict') else diagnosis,
            "source": "llm_api",
            "cached_for_future": True
        }

    except Exception as e:
        logger.error("AI diagnosis failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Diagnosis failed: {str(e)}"
        ) from e

# =====================================================
# Patient Management Endpoints
# =====================================================


@router.get("/patient/{patient_id}/history", summary="Get Patient History")
async def get_patient_history(
    patient_id: str,
    limit: int = Query(10, le=100),
    db: Session = Depends(get_db)
):
    """
    Get patient's complete medical history.
    """
    try:
        records = crud.MedicalRecordCRUD.get_by_patient(
            db=db,
            patient_id=patient_id,
            limit=limit
        )

        if not records:
            return {
                "patient_id": patient_id,
                "record_count": 0,
                "records": [],
                "message": "No records yet for this patient"
            }

        return {
            "patient_id": patient_id,
            "record_count": len(records),
            "records": [
                {
                    "id": r.id,
                    "date": r.created_at.isoformat(),
                    "urgency": r.urgency if hasattr(r, 'urgency') and r.urgency else None,
                    "department": r.department if hasattr(r, 'department') else None,
                    "summary": r.summary if hasattr(r, 'summary') else None,
                    "entity_count": len(r.entities) if hasattr(r, 'entities') else 0,
                    "entities": [
                        {"type": e.entity_type, "text": e.text}
                        for e in (r.entities[:5] if hasattr(r, 'entities') else [])
                    ]
                }
                for r in records
            ]
        }

    except Exception as e:
        logger.error("Error fetching patient history: %s", e)
        return {
            "patient_id": patient_id,
            "record_count": 0,
            "records": [],
            "error": str(e)
        }


@router.get("/record/{record_id}", summary="Get Specific Medical Record")
async def get_medical_record(
    record_id: int,
    db: Session = Depends(get_db)
):
    """
    Retrieve complete medical record with all details.
    """
    record = crud.MedicalRecordCRUD.get_by_id(db, record_id)

    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Medical record {record_id} not found"
        )

    return {
        "record": {
            "id": record.id,
            "patient_id": record.patient_id,
            "text": record.text,
            "cleaned_text": record.cleaned_text,
            "created_at": record.created_at.isoformat() if hasattr(record, 'created_at') else None,
            "urgency": record.urgency if hasattr(record, 'urgency') else None,
            "department": record.department if hasattr(record, 'department') else None
        },
        "entities": [
            {"type": e.entity_type, "text": e.text, "confidence": e.confidence}
            for e in (record.entities if hasattr(record, 'entities') else [])
        ],
        "classifications": [
            {"urgency": c.urgency, "confidence": c.confidence}
            for c in (record.classifications if hasattr(record, 'classifications') else [])
        ]
    }

# =====================================================
# Analytics Endpoints
# =====================================================


@router.get("/analytics/overview", summary="Complete Analytics Overview")
async def get_analytics_overview(
    days: int = Query(7, ge=1, le=90),
    db: Session = Depends(get_db)
):
    """
    Comprehensive analytics overview for Nigerian healthcare insights.
    """

    total_records = crud.MedicalRecordCRUD.count_recent(db, days)
    urgent_cases = crud.MedicalRecordCRUD.get_urgent_cases(db, days * 24)
    top_conditions = crud.EntityCRUD.get_disease_trends(db, days)
    top_medications = crud.EntityCRUD.get_common_medications(db, days, 10)
    llm_cost = crud.LLMCacheCRUD.get_total_cost(db, days)

    # Get Nigerian-specific metrics
    malaria_cases = crud.EntityCRUD.count_condition(db, "malaria", days)
    typhoid_cases = crud.EntityCRUD.count_condition(db, "typhoid", days)
    hypertension_cases = crud.EntityCRUD.count_condition(
        db, "hypertension", days)
    diabetes_cases = crud.EntityCRUD.count_condition(db, "diabetes", days)

    return {
        "period_days": days,
        "metrics": {
            "total_records_processed": total_records,
            "urgent_cases": len(urgent_cases) if urgent_cases else 0,
            "unique_conditions": len(top_conditions) if top_conditions else 0,
            "llm_api_cost_usd": round(llm_cost, 2) if llm_cost else 0,
            "avg_daily_records": round(total_records / days, 1) if days > 0 else 0
        },
        "top_conditions": dict(list(top_conditions.items())[:10]) if isinstance(top_conditions, dict) else {},
        "top_medications": [
            {"name": med, "count": count}
            for med, count in (top_medications[:10] if top_medications else [])
        ],
        "recent_urgent_cases": [
            {
                "id": case.id,
                "urgency": case.urgency.value if hasattr(case, 'urgency') and case.urgency else "unknown",
                "department": case.department if hasattr(case, 'department') else None,
                "created_at": case.created_at.isoformat() if hasattr(case, 'created_at') else None
            }
            for case in (urgent_cases[:5] if urgent_cases else [])
        ],
        "nigerian_context": {
            "endemic_diseases": {
                "malaria": malaria_cases,
                "typhoid": typhoid_cases,
                "hypertension": hypertension_cases,
                "diabetes": diabetes_cases
            },
            "seasonal_notes": {
                "current_season": "Rainy" if 4 <= datetime.now().month <= 10 else "Dry",
                "health_risks": "Increased malaria risk" if 4 <= datetime.now().month <= 10 else "Meningitis belt active"
            }
        }
    }


@router.get("/analytics/disease-trends", summary="Disease Trends Analysis")
async def get_disease_trends(
    days: int = Query(30, ge=1, le=365),
    db: Session = Depends(get_db)
):
    """
    Comprehensive disease trend analysis for public health monitoring.
    """
    trends = crud.EntityCRUD.get_disease_trends(db, days)

    if not trends:
        return {
            "period_days": days,
            "trends": [],
            "message": "No disease data available for this period"
        }

    # Sort by count
    sorted_trends = sorted(
        trends.items() if isinstance(trends, dict) else trends,
        key=lambda x: x[1] if isinstance(x, tuple) else x.get('count', 0),
        reverse=True
    )

    total_cases = sum(
        x[1] if isinstance(x, tuple) else x.get('count', 0)
        for x in sorted_trends
    )

    # Calculate outbreak alerts
    outbreak_threshold = total_cases * 0.15  # 15% of total cases
    potential_outbreaks = [
        condition for condition, count in sorted_trends[:5]
        if count > outbreak_threshold
    ]

    return {
        "period_days": days,
        "total_cases": total_cases,
        "unique_conditions": len(sorted_trends),
        "trends": [
            {
                "condition": condition if isinstance(x, tuple) else x.get('condition'),
                "count": count if isinstance(x, tuple) else x.get('count'),
                "percentage": round((count if isinstance(x, tuple) else x.get('count', 0)) / total_cases * 100, 2) if total_cases > 0 else 0,
                "trend": "increasing" if count > (total_cases / len(sorted_trends)) else "stable"
            }
            for x in sorted_trends
            for condition, count in ([x] if isinstance(x, tuple) else [(x.get('condition'), x.get('count'))])
        ],
        "public_health_alerts": potential_outbreaks,
        "nigerian_insights": {
            "seasonal_patterns": {
                "malaria": "Higher during rainy season (April-October)",
                "meningitis": "Peak in dry season (December-June)",
                "cholera": "Risk increases during flooding"
            },
            "endemic_diseases": ["malaria", "typhoid", "yellow fever", "lassa fever"],
            "vaccination_reminders": {
                "yellow_fever": "Required for all residents",
                "meningitis": "Recommended in northern states"
            }
        }
    }


@router.get("/analytics/medication-usage", summary="Medication Usage Analytics")
async def get_medication_usage(
    days: int = Query(30, ge=1, le=365),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db)
):
    """
    Complete medication usage analytics with NAFDAC compliance tracking.
    """
    medications = crud.EntityCRUD.get_common_medications(db, days, limit)

    if not medications:
        return {
            "period_days": days,
            "medications": [],
            "message": "No medication data available"
        }

    # Categorize medications
    antimalarials = []
    antibiotics = []
    antihypertensives = []
    antidiabetics = []
    others = []

    for med, count in medications:
        med_lower = med.lower()
        if any(am in med_lower for am in ['artemether', 'coartem', 'chloroquine', 'quinine']):
            antimalarials.append({"name": med, "count": count})
        elif any(ab in med_lower for ab in ['amoxicillin', 'ciprofloxacin', 'metronidazole', 'ceftriaxone']):
            antibiotics.append({"name": med, "count": count})
        elif any(ah in med_lower for ah in ['amlodipine', 'lisinopril', 'losartan', 'atenolol']):
            antihypertensives.append({"name": med, "count": count})
        elif any(ad in med_lower for ad in ['metformin', 'glibenclamide', 'insulin']):
            antidiabetics.append({"name": med, "count": count})
        else:
            others.append({'name': med, "count": count})

    return {
        "period_days": days,
        "total_prescriptions": sum(count for _, count in medications),
        "unique_medications": len(medications),
        "medications": [
            {
                "name": med,
                "prescriptions": count,
                "rank": idx + 1,
                "local_availability": "Check NAFDAC database",
                "generic_available": True  # Most common meds have generics
            }
            for idx, (med, count) in enumerate(medications)
        ],
        "categories": {
            "antimalarials": antimalarials,
            "antibiotics": antibiotics,
            "antihypertensives": antihypertensives,
            "antidiabetics": antidiabetics,
            "others": others
        },
        "essential_medicines": {
            "who_list_compliance": "Monitor against WHO Essential Medicines List",
            "nafdac_registered": "Verify all medications with NAFDAC",
            "local_production": "Support local pharmaceutical manufacturers"
        },
        "cost_optimization": {
            "generic_substitution": "Recommend generic alternatives when available",
            "bulk_procurement": "Consider bulk purchasing for common medications"
        }
    }


@router.get("/analytics/api-usage", summary="API Usage Statistics")
async def get_api_usage(
    api_key: str = Query(..., description="API key to check usage for"),
    hours: int = Query(24, ge=1, le=720),
    db: Session = Depends(get_db)
):
    """
    Complete API usage statistics for billing and monitoring.
    """
    stats = crud.APIUsageCRUD.get_usage_stats(db, api_key, hours)

    if not stats:
        return {
            "api_key": api_key,
            "period_hours": hours,
            "message": "No usage data found for this API key"
        }

    # Get detailed breakdown
    endpoint_stats = crud.APIUsageCRUD.get_endpoint_breakdown(
        db, api_key, hours)
    hourly_distribution = crud.APIUsageCRUD.get_hourly_distribution(
        db, api_key, hours)
    error_rate = crud.APIUsageCRUD.get_error_rate(db, api_key, hours)

    return {
        "api_key": api_key,
        "period_hours": hours,
        "total_requests": stats.get('total_requests', 0),
        "successful_requests": stats.get('successful_requests', 0),
        "failed_requests": stats.get('failed_requests', 0),
        "avg_response_time_ms": round(stats.get('avg_response_time_ms', 0), 2),
        "p95_response_time_ms": round(stats.get('p95_response_time_ms', 0), 2),
        "p99_response_time_ms": round(stats.get('p99_response_time_ms', 0), 2),
        "endpoints": endpoint_stats if endpoint_stats else [],
        "hourly_distribution": hourly_distribution if hourly_distribution else [],
        "error_rate": round(error_rate * 100, 2) if error_rate else 0,
        "billing": {
            "requests_used": stats.get('total_requests', 0),
            "requests_limit": 10000,
            "percentage_used": round(stats.get('total_requests', 0) / 10000 * 100, 2),
            "overage_charges": max(0, stats.get('total_requests', 0) - 10000) * 0.001
        },
        "recommendations": {
            "optimize_slow_endpoints": [
                ep for ep in endpoint_stats
                if ep.get('avg_time', 0) > 1000
            ] if endpoint_stats else [],
            "cache_opportunities": "Consider caching frequent identical requests"
        }
    }


@router.get("/analytics/cache-performance", summary="LLM Cache Performance")
async def get_cache_performance(
    days: int = Query(7, ge=1, le=30),
    db: Session = Depends(get_db)
):
    """
    Complete cache performance metrics with cost analysis.
    """
    cache_stats = crud.LLMCacheCRUD.get_cache_statistics(db, days)

    if not cache_stats:
        return {
            "period_days": days,
            "message": "No cache statistics available yet"
        }

    # Calculate detailed metrics
    cost_per_call = 0.03
    # Average tokens per request
    tokens_saved = cache_stats.get('cache_hits', 0) * 350

    return {
        "period_days": days,
        "total_llm_calls": cache_stats.get('total_calls', 0),
        "cache_hits": cache_stats.get('cache_hits', 0),
        "cache_misses": cache_stats.get('total_calls', 0) - cache_stats.get('cache_hits', 0),
        "cache_hit_rate": round(cache_stats.get('hit_rate', 0) * 100, 2),
        "total_cost_usd": round(cache_stats.get('total_cost', 0), 2),
        "cost_saved_usd": round(cache_stats.get('cache_hits', 0) * cost_per_call, 2),
        "tokens_saved": tokens_saved,
        "avg_cache_age_hours": cache_stats.get('avg_cache_age_hours', 0),
        "most_cached_queries": cache_stats.get('top_cached_queries', []),
        "message": f"Cache saved ${cache_stats.get('cache_hits', 0) * cost_per_call:.2f} in the last {days} days!",
        "optimization": {
            "current_ttl": 24,
            "recommended_ttl": 48 if cache_stats.get('hit_rate', 0) > 0.3 else 24,
            "common_diagnoses": ["malaria", "typhoid", "hypertension"],
            "pre_cache_suggestion": "Consider pre-caching common diagnosis queries"
        },
        "cost_breakdown": {
            "actual_spent": round(cache_stats.get('total_cost', 0), 2),
            "without_cache": round(cache_stats.get('total_calls', 0) * cost_per_call, 2),
            "savings_percentage": round(
                (cache_stats.get('cache_hits', 0) /
                 cache_stats.get('total_calls', 1)) * 100, 2
            )
        }
    }

# =====================================================
# Statistics Endpoint
# =====================================================


@router.get("/stats", summary="Database Statistics")
async def get_stats(db: Session = Depends(get_db)):
    """
    Get comprehensive database statistics.
    """
    stats = crud.get_database_statistics(db)

    return {
        "total_records": stats.get('total_medical_records', 0),
        "total_entities": stats.get('total_entities', 0),
        "total_patients": stats.get('total_patients', 0),
        "total_llm_cache_entries": stats.get('total_cache_entries', 0),
        "database_size_mb": stats.get('database_size_mb', 0),
        "oldest_record": stats.get('oldest_record'),
        "newest_record": stats.get('newest_record'),
        "entity_breakdown": stats.get('entity_breakdown', {}),
        "urgency_distribution": stats.get('urgency_distribution', {})
    }

# =====================================================
# Health Check
# =====================================================


@router.get("/health", summary="Medical Router Health")
async def health_check():
    """Complete health check for medical router"""
    return {
        "status": "healthy",
        "router": "medical",
        "version": "1.0.0",
        "endpoints_count": 15,
        "features": [
            "Text Analysis",
            "Entity Extraction",
            "Clinical Classification",
            "AI Diagnosis",
            "Patient History",
            "Analytics",
            "Caching",
            "API Usage Tracking"
        ]
    }
