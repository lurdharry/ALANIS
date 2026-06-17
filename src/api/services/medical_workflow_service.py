"""
Medical Workflow Service
========================
Application-level service that composes the NLP pipeline (:class:`MedicalService`)
with persistence and analytics. Routers delegate to this layer so that HTTP
handlers stay thin and free of business logic or database orchestration.

The request-scoped SQLAlchemy ``Session`` is passed into each method rather than
held on the instance, matching FastAPI's per-request dependency lifecycle.
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from src.database import crud
from src.api.services.medical_service import MedicalService

logger = logging.getLogger(__name__)

_CACHE_MAX_AGE_HOURS = 24
_OUTBREAK_SHARE_THRESHOLD = 0.15
_LLM_COST_PER_CALL_USD = 0.03
_TOKENS_PER_CACHED_CALL = 350
_API_REQUEST_LIMIT = 10_000
_API_OVERAGE_RATE_USD = 0.001
_RAINY_SEASON_MONTHS = range(4, 11)

class MedicalWorkflowService:
    """Coordinates NLP processing, persistence, and analytics for the API."""

    def __init__(self, medical_service: MedicalService):
        self._medical = medical_service

    @property
    def medical_llm(self):
        """Expose the underlying LLM (or None) for availability checks."""
        return self._medical.medical_llm

    def analyze_text(
        self,
        db: Session,
        *,
        text: str,
        patient_id: Optional[str],
        extract_sections: bool,
        save_to_db: bool,
    ) -> Dict[str, Any]:
        """Run the rule-based pipeline (no AI) and optionally persist it."""
        result = self._medical.process_clinical_text(
            text=text,
            enable_ai=False,
            extract_sections=extract_sections,
        )

        if save_to_db:
            self._persist_record(
                db,
                text=text,
                result=result,
                patient_id=patient_id,
            )

        result['patient_id'] = patient_id
        return result

    def process_text(
        self,
        db: Session,
        *,
        text: str,
        enable_ai: bool,
        extract_sections: bool,
        save_to_db: bool,
        patient_id: Optional[str],
        api_key: Optional[str],
        client_ip: Optional[str],
    ) -> Dict[str, Any]:
        """Run the full pipeline with persistence, classification, and usage logging."""
        logger.info("Processing text (length: %s)", len(text))

        try:
            result = self._medical.process_clinical_text(
                text=text,
                enable_ai=enable_ai,
                extract_sections=extract_sections,
            )

            if save_to_db:
                record = self._persist_record(
                    db,
                    text=text,
                    result=result,
                    patient_id=patient_id,
                    created_by=api_key,
                )
                self._persist_classification(db, record.id, result)

                if api_key:
                    crud.APIUsageCRUD.log_request(
                        db=db,
                        endpoint="/medical/process",
                        method="POST",
                        ip_address=client_ip or "unknown",
                        status_code=200,
                        response_time_ms=result.get('processing_time_ms', 0),
                        api_key=api_key,
                    )

            return result

        except Exception as exc:
            logger.error("Processing failed: %s", exc)
            if api_key and save_to_db:
                crud.APIUsageCRUD.log_request(
                    db=db,
                    endpoint="/medical/process",
                    method="POST",
                    ip_address=client_ip or "unknown",
                    status_code=500,
                    error_message=str(exc),
                    api_key=api_key,
                )
            raise

    def suggest_diagnosis(
        self,
        db: Session,
        *,
        symptoms: List[str],
        history: Optional[str],
        vitals: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """AI-powered diagnosis with response caching."""
        if not self.medical_llm:
            return {
                "diagnosis": {
                    "message": "AI diagnosis not available",
                    "suggestion": "Enable LLM by setting LLM_API_KEY",
                    "fallback": "Using rule-based analysis instead",
                },
                "source": "rules",
                "symptoms_received": symptoms,
            }

        prompt = self._build_diagnosis_prompt(symptoms, history, vitals)

        cached_response = crud.LLMCacheCRUD.get_cached_response(
            db=db, prompt=prompt, max_age_hours=_CACHE_MAX_AGE_HOURS
        )
        if cached_response:
            logger.info("Using cached LLM response")
            return {
                "diagnosis": cached_response,
                "source": "cache",
                "cost_saved": f"${_LLM_COST_PER_CALL_USD:.2f}",
                "cached_at": cached_response.get('created_at'),
            }

        logger.info("No cache found, calling LLM API...")
        diagnosis = self.medical_llm.suggest_diagnosis(
            symptoms=symptoms, history=history, vitals=vitals
        )
        diagnosis_dict = self._to_dict(diagnosis)

        crud.LLMCacheCRUD.save_response(
            db=db,
            prompt=prompt,
            response=diagnosis_dict,
            model_name=getattr(self.medical_llm, 'model', "gpt-4"),
            tokens={
                'prompt_tokens': 150,
                'completion_tokens': 200,
                'total_tokens': 350,
            },
        )

        return {
            "diagnosis": diagnosis_dict,
            "source": "llm_api",
            "cached_for_future": True,
        }

    def get_patient_history(
        self, db: Session, patient_id: str, limit: int
    ) -> Dict[str, Any]:
        """Return a patient's recent records (empty payload when none exist)."""
        records = crud.MedicalRecordCRUD.get_by_patient(
            db=db, patient_id=patient_id, limit=limit
        )

        if not records:
            return {
                "patient_id": patient_id,
                "record_count": 0,
                "records": [],
                "message": "No records yet for this patient",
            }

        return {
            "patient_id": patient_id,
            "record_count": len(records),
            "records": [self._summarize_record(r) for r in records],
        }

    def get_record(self, db: Session, record_id: int) -> Optional[Dict[str, Any]]:
        """Return a full record payload, or None if it does not exist."""
        record = crud.MedicalRecordCRUD.get_by_id(db, record_id)
        if not record:
            return None

        return {
            "record": {
                "id": record.id,
                "patient_id": record.patient_id,
                "text": record.text,
                "cleaned_text": record.cleaned_text,
                "created_at": record.created_at.isoformat() if record.created_at else None,
                "urgency": record.urgency,
                "department": record.department,
            },
            "entities": [
                {"type": e.entity_type, "text": e.text, "confidence": e.confidence}
                for e in record.entities
            ],
            "classifications": [
                {"urgency": c.urgency, "confidence": c.confidence}
                for c in record.classifications
            ],
        }

    def analytics_overview(self, db: Session, days: int) -> Dict[str, Any]:
        """Aggregate headline metrics plus Nigerian-context insights."""
        total_records = crud.MedicalRecordCRUD.count_recent(db, days)
        urgent_cases = crud.MedicalRecordCRUD.get_urgent_cases(db, days * 24)
        top_conditions = crud.EntityCRUD.get_disease_trends(db, days)
        top_medications = crud.EntityCRUD.get_common_medications(db, days, 10)
        llm_cost = crud.LLMCacheCRUD.get_total_cost(db, days)

        endemic = {
            disease: crud.EntityCRUD.count_condition(db, disease, days)
            for disease in ("malaria", "typhoid", "hypertension", "diabetes")
        }

        return {
            "period_days": days,
            "metrics": {
                "total_records_processed": total_records,
                "urgent_cases": len(urgent_cases) if urgent_cases else 0,
                "unique_conditions": len(top_conditions) if top_conditions else 0,
                "llm_api_cost_usd": round(llm_cost, 2) if llm_cost else 0,
                "avg_daily_records": round(total_records / days, 1) if days > 0 else 0,
            },
            "top_conditions": dict(list(top_conditions.items())[:10]),
            "top_medications": [
                {"name": med, "count": count}
                for med, count in (top_medications[:10] if top_medications else [])
            ],
            "recent_urgent_cases": [
                {
                    "id": case.id,
                    "urgency": case.urgency,
                    "department": case.department,
                    "created_at": case.created_at.isoformat() if case.created_at else None,
                }
                for case in (urgent_cases[:5] if urgent_cases else [])
            ],
            "nigerian_context": {
                "endemic_diseases": endemic,
                "seasonal_notes": self._seasonal_notes(),
            },
        }

    def disease_trends(self, db: Session, days: int) -> Dict[str, Any]:
        """Rank disease occurrences and flag potential outbreaks."""
        trends = crud.EntityCRUD.get_disease_trends(db, days)

        if not trends:
            return {
                "period_days": days,
                "trends": [],
                "message": "No disease data available for this period",
            }

        sorted_trends = sorted(
            trends.items(), key=lambda item: item[1], reverse=True
        )
        total_cases = sum(count for _, count in sorted_trends)
        outbreak_threshold = total_cases * _OUTBREAK_SHARE_THRESHOLD
        average = total_cases / len(sorted_trends) if sorted_trends else 0

        return {
            "period_days": days,
            "total_cases": total_cases,
            "unique_conditions": len(sorted_trends),
            "trends": [
                {
                    "condition": condition,
                    "count": count,
                    "percentage": round(count / total_cases * 100, 2) if total_cases > 0 else 0,
                    "trend": "increasing" if count > average else "stable",
                }
                for condition, count in sorted_trends
            ],
            "public_health_alerts": [
                condition for condition, count in sorted_trends[:5]
                if count > outbreak_threshold
            ],
            "nigerian_insights": {
                "seasonal_patterns": {
                    "malaria": "Higher during rainy season (April-October)",
                    "meningitis": "Peak in dry season (December-June)",
                    "cholera": "Risk increases during flooding",
                },
                "endemic_diseases": ["malaria", "typhoid", "yellow fever", "lassa fever"],
                "vaccination_reminders": {
                    "yellow_fever": "Required for all residents",
                    "meningitis": "Recommended in northern states",
                },
            },
        }

    def medication_usage(self, db: Session, days: int, limit: int) -> Dict[str, Any]:
        """Rank medications and categorise them by therapeutic class."""
        medications = crud.EntityCRUD.get_common_medications(db, days, limit)

        if not medications:
            return {
                "period_days": days,
                "medications": [],
                "message": "No medication data available",
            }

        categories = self._categorize_medications(medications)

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
                    "generic_available": True,
                }
                for idx, (med, count) in enumerate(medications)
            ],
            "categories": categories,
            "essential_medicines": {
                "who_list_compliance": "Monitor against WHO Essential Medicines List",
                "nafdac_registered": "Verify all medications with NAFDAC",
                "local_production": "Support local pharmaceutical manufacturers",
            },
            "cost_optimization": {
                "generic_substitution": "Recommend generic alternatives when available",
                "bulk_procurement": "Consider bulk purchasing for common medications",
            },
        }

    def api_usage(self, db: Session, api_key: str, hours: int) -> Dict[str, Any]:
        """Usage, performance, and billing statistics for an API key."""
        stats = crud.APIUsageCRUD.get_usage_stats(db, api_key, hours)

        if not stats:
            return {
                "api_key": api_key,
                "period_hours": hours,
                "message": "No usage data found for this API key",
            }

        endpoint_stats = crud.APIUsageCRUD.get_endpoint_breakdown(db, api_key, hours) or []
        hourly_distribution = crud.APIUsageCRUD.get_hourly_distribution(db, api_key, hours) or []
        error_rate = crud.APIUsageCRUD.get_error_rate(db, api_key, hours)
        total_requests = stats.get('total_requests', 0)

        return {
            "api_key": api_key,
            "period_hours": hours,
            "total_requests": total_requests,
            "successful_requests": stats.get('successful_requests', 0),
            "failed_requests": stats.get('failed_requests', 0),
            "avg_response_time_ms": round(stats.get('avg_response_time_ms', 0), 2),
            "p95_response_time_ms": round(stats.get('p95_response_time_ms', 0), 2),
            "p99_response_time_ms": round(stats.get('p99_response_time_ms', 0), 2),
            "endpoints": endpoint_stats,
            "hourly_distribution": hourly_distribution,
            "error_rate": round(error_rate * 100, 2) if error_rate else 0,
            "billing": {
                "requests_used": total_requests,
                "requests_limit": _API_REQUEST_LIMIT,
                "percentage_used": round(total_requests / _API_REQUEST_LIMIT * 100, 2),
                "overage_charges": (
                    max(0, total_requests - _API_REQUEST_LIMIT) * _API_OVERAGE_RATE_USD
                ),
            },
            "recommendations": {
                "optimize_slow_endpoints": [
                    ep for ep in endpoint_stats if ep.get('avg_time', 0) > 1000
                ],
                "cache_opportunities": "Consider caching frequent identical requests",
            },
        }

    def cache_performance(self, db: Session, days: int) -> Dict[str, Any]:
        """LLM cache hit/cost analysis."""
        cache_stats = crud.LLMCacheCRUD.get_cache_statistics(db, days)

        if not cache_stats:
            return {
                "period_days": days,
                "message": "No cache statistics available yet",
            }

        total_calls = cache_stats.get('total_calls', 0)
        cache_hits = cache_stats.get('cache_hits', 0)
        hit_rate = cache_stats.get('hit_rate', 0)
        saved_usd = cache_hits * _LLM_COST_PER_CALL_USD

        return {
            "period_days": days,
            "total_llm_calls": total_calls,
            "cache_hits": cache_hits,
            "cache_misses": total_calls - cache_hits,
            "cache_hit_rate": round(hit_rate * 100, 2),
            "total_cost_usd": round(cache_stats.get('total_cost', 0), 2),
            "cost_saved_usd": round(saved_usd, 2),
            "tokens_saved": cache_hits * _TOKENS_PER_CACHED_CALL,
            "avg_cache_age_hours": cache_stats.get('avg_cache_age_hours', 0),
            "most_cached_queries": cache_stats.get('top_cached_queries', []),
            "message": f"Cache saved ${saved_usd:.2f} in the last {days} days!",
            "optimization": {
                "current_ttl": _CACHE_MAX_AGE_HOURS,
                "recommended_ttl": 48 if hit_rate > 0.3 else 24,
                "common_diagnoses": ["malaria", "typhoid", "hypertension"],
                "pre_cache_suggestion": "Consider pre-caching common diagnosis queries",
            },
            "cost_breakdown": {
                "actual_spent": round(cache_stats.get('total_cost', 0), 2),
                "without_cache": round(total_calls * _LLM_COST_PER_CALL_USD, 2),
                "savings_percentage": (
                    round(cache_hits / total_calls * 100, 2) if total_calls else 0
                ),
            },
        }

    def database_stats(self, db: Session) -> Dict[str, Any]:
        """Headline database counts and breakdowns."""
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
            "urgency_distribution": stats.get('urgency_distribution', {}),
        }

    def _persist_record(
        self,
        db: Session,
        *,
        text: str,
        result: Dict[str, Any],
        patient_id: Optional[str],
        created_by: Optional[str] = None,
    ):
        """Create a medical record (and its entities) from a pipeline result."""
        record = crud.MedicalRecordCRUD.create(
            db=db,
            text=text,
            cleaned_text=result.get('cleaned_text', text),
            patient_id=patient_id,
            urgency=result.get('urgency'),
            department=result.get('department'),
            created_by=created_by,
        )

        if result.get('entities'):
            crud.EntityCRUD.bulk_create(
                db=db,
                medical_record_id=record.id,
                entities=result['entities'],
            )

        result['record_id'] = record.id
        result['saved_to_db'] = True
        return record

    @staticmethod
    def _persist_classification(db: Session, record_id: int, result: Dict[str, Any]) -> None:
        """Persist classification details when present."""
        if not (result.get('urgency') or result.get('department')):
            return

        crud.ClassificationCRUD.create(
            db=db,
            medical_record_id=record_id,
            urgency=result.get('urgency'),
            department=result.get('department'),
            confidence=result.get('confidence_score', 0.0),
            risk_factors=result.get('risk_factors', []),
            red_flags=result.get('red_flags', []),
        )

    @staticmethod
    def _summarize_record(record) -> Dict[str, Any]:
        """Compact record summary used in patient-history listings."""
        entities = record.entities or []
        return {
            "id": record.id,
            "date": record.created_at.isoformat() if record.created_at else None,
            "urgency": record.urgency,
            "department": record.department,
            "summary": record.summary,
            "entity_count": len(entities),
            "entities": [
                {"type": e.entity_type, "text": e.text}
                for e in entities[:5]
            ],
        }

    @staticmethod
    def _build_diagnosis_prompt(
        symptoms: List[str],
        history: Optional[str],
        vitals: Optional[Dict[str, Any]],
    ) -> str:
        """Build the cache key / LLM prompt for a diagnosis request."""
        prompt = f"Diagnose based on symptoms: {', '.join(symptoms)}"
        if history:
            prompt += f"\nHistory: {history}"
        if vitals:
            prompt += f"\nVitals: {vitals}"
        return prompt

    @staticmethod
    def _to_dict(value: Any) -> Any:
        """Normalise an LLM result object to a JSON-serialisable dict."""
        return value.to_dict() if hasattr(value, 'to_dict') else value

    @staticmethod
    def _seasonal_notes() -> Dict[str, str]:
        """Season-aware public-health notes for the Nigerian context."""
        is_rainy = datetime.now().month in _RAINY_SEASON_MONTHS
        return {
            "current_season": "Rainy" if is_rainy else "Dry",
            "health_risks": "Increased malaria risk" if is_rainy else "Meningitis belt active",
        }

    @staticmethod
    def _categorize_medications(medications: List[tuple]) -> Dict[str, List[Dict[str, Any]]]:
        """Group medications into therapeutic classes by name match."""
        class_keywords = {
            "antimalarials": ('artemether', 'coartem', 'chloroquine', 'quinine'),
            "antibiotics": ('amoxicillin', 'ciprofloxacin', 'metronidazole', 'ceftriaxone'),
            "antihypertensives": ('amlodipine', 'lisinopril', 'losartan', 'atenolol'),
            "antidiabetics": ('metformin', 'glibenclamide', 'insulin'),
        }
        categories: Dict[str, List[Dict[str, Any]]] = {
            key: [] for key in class_keywords
        }
        categories["others"] = []

        for med, count in medications:
            med_lower = med.lower()
            entry = {"name": med, "count": count}
            for category, keywords in class_keywords.items():
                if any(keyword in med_lower for keyword in keywords):
                    categories[category].append(entry)
                    break
            else:
                categories["others"].append(entry)

        return categories
