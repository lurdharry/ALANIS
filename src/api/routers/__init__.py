"""
API Routers Package
===================
Contains all API endpoint routers organized by functionality.
"""

from .medical_router import router as medical_router

__all__ = [
    "medical_router"
]

# Router prefixes and tags for organization
ROUTER_CONFIG = {
    "medical": {
        "prefix": "/medical",
        "tags": ["medical"],
        "description": "Medical text processing endpoints"
    }
}
