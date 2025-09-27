"""
FastAPI Application - Main Entry Point
=======================================
The main FastAPI application that brings everything together.
This is what runs when you start the server.
"""


import logging
import time
from contextlib import asynccontextmanager


from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.config import settings
from src.api.routers import medical_router
from src.api.dependencies import check_dependencies_health
from src.config.api import API_DESCRIPTION, API_TAGS, API_TITLE


# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================
# LIFESPAN EVENTS
# ============================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifecycle.
    Runs on startup and shutdown.
    """
    # Startup
    logger.info("🚀 Starting Alanis Healthcare API...")

    # Check dependencies health
    health_db = check_dependencies_health()
    for component, status_db in health_db.items():
        logger.info("  ✓ %s: %d", component, status_db)

    logger.info("📍 API running at http://%s:%d", settings.HOST, settings.PORT)
    logger.info(
        "📚 Documentation at http://%s:%d/docs", settings.HOST, settings.PORT)

    yield

    # Shutdown
    logger.info("🛑 Shutting down Alanis Healthcare API...")


app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    openapi_tags=API_TAGS,
    lifespan=lifespan
)


# ============================================
# MIDDLEWARE
# ============================================

# CORS Middleware (for web frontends)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# GZip Middleware (compress responses)
app.add_middleware(GZipMiddleware, minimum_size=1000)


# Request timing middleware
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Add processing time to response headers"""
    start_time = time.time()

    # Process request
    response = await call_next(request)

    # Calculate processing time
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = f"{process_time:.3f}"

    # Log request
    logger.info(
        "%s %s - %d - %.3fs",
        request.method,
        request.url.path,
        response.status_code,
        process_time,
    )

    return response


# ============================================
# EXCEPTION HANDLERS
# ============================================

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle validation errors with clear messages"""

    # Extract error details
    errors = []
    for error in exc.errors():
        field = " -> ".join(str(loc) for loc in error['loc'])
        message = error['msg']
        errors.append(f"{field}: {message}")

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Validation Error",
            "details": errors,
            "message": "Please check your input and try again"
        }
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """Handle HTTP exceptions with consistent format"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code,
            "path": str(request.url.path)
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions"""
    logger.error("Unhandled exception: %s", exc, exc_info=True)

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal Server Error",
            "message": "An unexpected error occurred. Please try again later.",
            "type": type(exc).__name__
        }
    )


# ============================================
# ROOT ENDPOINTS
# ============================================

@app.get("/", tags=["root"])
async def root():
    """Root endpoint - API information"""
    return {
        "name": API_TITLE,
        "version": "1.0.0",
        "status": "operational",
        "description": "Medical NLP API for Nigerian Healthcare",
        "documentation": "/docs",
        "health": "/health",
        "endpoints": {
            "medical": "/api/v1/medical",
            "health_check": "/health",
            "metrics": "/metrics"
        }
    }


@app.get("/health", tags=["health"])
async def health():
    """
    Health check endpoint for monitoring.
    Used by load balancers and monitoring systems.
    """
    health_status = check_dependencies_health()

    all_healthy = all(
        status == "healthy" or status == "not configured"
        for status in health_status.values()
    )

    return {
        "status": "healthy" if all_healthy else "degraded",
        "timestamp": time.time(),
        "environment": settings.ENVIRONMENT,
        "components": health_status,
        "version": "1.0.0"
    }


@app.get("/metrics", tags=["monitoring"])
async def metrics():
    """
    Basic metrics endpoint for monitoring.
    In production, use Prometheus or similar.
    """
    return {
        "uptime_seconds": time.time(),
        "environment": settings.ENVIRONMENT,
        "llm_enabled": settings.ENABLE_LLM,
        "cache_enabled": settings.ENABLE_CACHE,
        "api_version": "1.0.0"
    }


# ============================================
# INCLUDE ROUTERS
# ============================================

# Include medical endpoints
app.include_router(
    medical_router,
    prefix="/api/v1",
    tags=["medical"]
)


# ============================================
# STARTUP MESSAGE
# ============================================

@app.on_event("startup")
async def startup_message():
    """Print startup message"""
    print("\n" + "="*50)
    print("🏥 ALANIS HEALTHCARE NLP API")
    print("="*50)
    print(f"Environment: {settings.ENVIRONMENT}")
    print(f"LLM: {'Enabled' if settings.ENABLE_LLM else 'Disabled'}")
    print(f"Cache: {'Enabled' if settings.ENABLE_CACHE else 'Disabled'}")
    print(f"Debug: {'ON' if settings.DEBUG else 'OFF'}")
    print("="*50 + "\n")


# ============================================
# MAIN ENTRY POINT
# ============================================

if __name__ == "__main__":
    """
    Run the application directly with uvicorn.
    For development only - use gunicorn/uvicorn workers in production.
    """
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
        access_log=True,
        workers=1 if settings.DEBUG else settings.WORKERS
    )
