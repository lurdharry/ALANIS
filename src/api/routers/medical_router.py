"""
Medical Router
==============
HTTP layer for the medical NLP API. Handlers are intentionally thin: they
validate input, delegate to :class:`MedicalWorkflowService`, and translate
results (or failures) into HTTP responses. All orchestration, persistence, and
analytics live in the service layer.
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, status, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.database import get_db
from src.api.dependencies import (
    get_medical_workflow_service,
    validate_text_input,
)
from src.api.services.medical_workflow_service import MedicalWorkflowService

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/medical",
    tags=["medical"],
)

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

@router.post("/analyze", summary="Analyze Medical Text")
async def analyze_text(
    request: AnalyzeRequest,
    workflow: MedicalWorkflowService = Depends(get_medical_workflow_service),
    db: Session = Depends(get_db),
):
    """Analyze medical text - main endpoint for testing."""
    try:
        return workflow.analyze_text(
            db,
            text=validate_text_input(request.text),
            patient_id=request.patient_id,
            extract_sections=request.extract_sections,
            save_to_db=request.save_to_db,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Analysis failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analysis failed: {exc}",
        ) from exc

@router.post("/process", summary="Process Medical Text (Full Pipeline)")
async def process_medical_text(
    request: ProcessTextRequest,
    workflow: MedicalWorkflowService = Depends(get_medical_workflow_service),
    db: Session = Depends(get_db),
):
    """Process medical text with the complete pipeline and database integration."""
    try:
        return workflow.process_text(
            db,
            text=validate_text_input(request.text),
            enable_ai=request.enable_ai,
            extract_sections=request.extract_sections,
            save_to_db=request.save_to_db,
            patient_id=request.patient_id,
            api_key=request.api_key,
            client_ip=request.client_ip,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Processing failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Processing failed: {exc}",
        ) from exc

@router.post("/diagnose", summary="AI-Powered Diagnosis with Caching")
async def suggest_diagnosis(
    request: DiagnosisRequest,
    workflow: MedicalWorkflowService = Depends(get_medical_workflow_service),
    db: Session = Depends(get_db),
):
    """AI-powered diagnosis with response caching."""
    try:
        return workflow.suggest_diagnosis(
            db,
            symptoms=request.symptoms,
            history=request.history,
            vitals=request.vitals,
        )
    except Exception as exc:
        logger.error("AI diagnosis failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Diagnosis failed: {exc}",
        ) from exc

@router.get("/patient/{patient_id}/history", summary="Get Patient History")
async def get_patient_history(
    patient_id: str,
    limit: int = Query(10, le=100),
    workflow: MedicalWorkflowService = Depends(get_medical_workflow_service),
    db: Session = Depends(get_db),
):
    """Get a patient's complete medical history."""
    return workflow.get_patient_history(db, patient_id, limit)

@router.get("/record/{record_id}", summary="Get Specific Medical Record")
async def get_medical_record(
    record_id: int,
    workflow: MedicalWorkflowService = Depends(get_medical_workflow_service),
    db: Session = Depends(get_db),
):
    """Retrieve a complete medical record with all details."""
    record = workflow.get_record(db, record_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Medical record {record_id} not found",
        )
    return record

@router.get("/analytics/overview", summary="Complete Analytics Overview")
async def get_analytics_overview(
    days: int = Query(7, ge=1, le=90),
    workflow: MedicalWorkflowService = Depends(get_medical_workflow_service),
    db: Session = Depends(get_db),
):
    """Comprehensive analytics overview for Nigerian healthcare insights."""
    return workflow.analytics_overview(db, days)

@router.get("/analytics/disease-trends", summary="Disease Trends Analysis")
async def get_disease_trends(
    days: int = Query(30, ge=1, le=365),
    workflow: MedicalWorkflowService = Depends(get_medical_workflow_service),
    db: Session = Depends(get_db),
):
    """Disease trend analysis for public health monitoring."""
    return workflow.disease_trends(db, days)

@router.get("/analytics/medication-usage", summary="Medication Usage Analytics")
async def get_medication_usage(
    days: int = Query(30, ge=1, le=365),
    limit: int = Query(20, ge=1, le=100),
    workflow: MedicalWorkflowService = Depends(get_medical_workflow_service),
    db: Session = Depends(get_db),
):
    """Medication usage analytics with NAFDAC compliance tracking."""
    return workflow.medication_usage(db, days, limit)

@router.get("/analytics/api-usage", summary="API Usage Statistics")
async def get_api_usage(
    api_key: str = Query(..., description="API key to check usage for"),
    hours: int = Query(24, ge=1, le=720),
    workflow: MedicalWorkflowService = Depends(get_medical_workflow_service),
    db: Session = Depends(get_db),
):
    """API usage statistics for billing and monitoring."""
    return workflow.api_usage(db, api_key, hours)

@router.get("/analytics/cache-performance", summary="LLM Cache Performance")
async def get_cache_performance(
    days: int = Query(7, ge=1, le=30),
    workflow: MedicalWorkflowService = Depends(get_medical_workflow_service),
    db: Session = Depends(get_db),
):
    """LLM cache performance metrics with cost analysis."""
    return workflow.cache_performance(db, days)

@router.get("/stats", summary="Database Statistics")
async def get_stats(
    workflow: MedicalWorkflowService = Depends(get_medical_workflow_service),
    db: Session = Depends(get_db),
):
    """Get comprehensive database statistics."""
    return workflow.database_stats(db)

@router.get("/health", summary="Medical Router Health")
async def health_check():
    """Health check for the medical router."""
    return {
        "status": "healthy",
        "router": "medical",
        "endpoints": [
            "Text Analysis",
            "Entity Extraction",
            "Clinical Classification",
            "AI Diagnosis",
            "Patient History",
            "Analytics",
            "Caching",
            "API Usage Tracking",
        ],
    }
