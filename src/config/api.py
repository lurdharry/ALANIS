
# API metadata for documentation
API_TITLE = "Alanis Healthcare NLP API"
API_DESCRIPTION = """
## Medical NLP API for Nigerian Healthcare

This API provides:
- **Text Processing**: Clean and normalize medical text
- **Entity Extraction**: Extract medications, conditions, symptoms
- **Clinical Classification**: Urgency triage and department routing
- **AI Insights**: LLM-powered diagnosis and treatment suggestions

### Optimized for Nigerian Healthcare:
- Recognizes local disease patterns (malaria, typhoid)
- Handles Nigerian medication names
- Considers resource constraints
- Supports offline operation for core features
"""

# API tags for endpoint grouping
API_TAGS = [
    {
        "name": "health",
        "description": "Health check endpoints"
    },
    {
        "name": "process",
        "description": "Medical text processing"
    },
    {
        "name": "extract",
        "description": "Entity extraction"
    },
    {
        "name": "classify",
        "description": "Clinical classification"
    },
    {
        "name": "ai",
        "description": "AI-powered insights"
    }
]
