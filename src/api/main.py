"""
FastAPI Application - Main Entry Point
=======================================
Builds and configures the Alanis Healthcare NLP API.

The module exposes a single application factory, :func:`create_app`, and a
ready-to-serve ``app`` instance. Keeping construction inside a factory makes the
wiring explicit, import-side-effect free, and trivial to exercise from tests.
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Awaitable, Callable

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.config import settings
from src.config.api import API_DESCRIPTION, API_TAGS, API_TITLE
from src.api.routers import medical_router
from src.api.dependencies import check_dependencies_health

logger = logging.getLogger(__name__)

_UNHEALTHY_MARKER = "error:"

_GZIP_MINIMUM_SIZE = 1000

def _configure_logging() -> None:
    """Configure the root logger from settings (idempotent)."""
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

def _log_startup_banner() -> None:
    """Emit a human-readable summary of the running configuration."""
    logger.info("=" * 50)
    logger.info("%s", API_TITLE)
    logger.info("=" * 50)
    logger.info("Environment: %s", settings.ENVIRONMENT)
    logger.info("LLM:   %s", "Enabled" if settings.ENABLE_LLM else "Disabled")
    logger.info("Cache: %s", "Enabled" if settings.ENABLE_CACHE else "Disabled")
    logger.info("Debug: %s", "ON" if settings.DEBUG else "OFF")
    logger.info("=" * 50)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage the application lifecycle (startup and shutdown)."""
    logger.info("Starting Alanis Healthcare API...")
    _log_startup_banner()

    for component, component_status in check_dependencies_health().items():
        logger.info("  %s: %s", component, component_status)

    logger.info("API running at http://%s:%d", settings.HOST, settings.PORT)
    logger.info("Documentation at http://%s:%d/docs", settings.HOST, settings.PORT)

    yield

    logger.info("Shutting down Alanis Healthcare API...")

def _register_middleware(app: FastAPI) -> None:
    """Attach cross-cutting middleware to the application."""
    allowed_origins = getattr(settings, "CORS_ORIGINS", None) or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=allowed_origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.add_middleware(GZipMiddleware, minimum_size=_GZIP_MINIMUM_SIZE)

    @app.middleware("http")
    async def add_process_time_header(
        request: Request,
        call_next: Callable[[Request], Awaitable[JSONResponse]],
    ):
        """Time each request and expose the duration via a response header."""
        start_time = time.perf_counter()
        response = await call_next(request)
        process_time = time.perf_counter() - start_time

        response.headers["X-Process-Time"] = f"{process_time:.3f}"
        logger.info(
            "%s %s - %d - %.3fs",
            request.method,
            request.url.path,
            response.status_code,
            process_time,
        )
        return response

def _register_exception_handlers(app: FastAPI) -> None:
    """Register handlers that produce consistent JSON error payloads."""

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ):
        """Return validation errors as a flat, readable list."""
        errors = [
            f"{' -> '.join(str(loc) for loc in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "Validation Error",
                "details": errors,
                "message": "Please check your input and try again",
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ):
        """Return HTTP exceptions in the shared error format."""
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.detail,
                "status_code": exc.status_code,
                "path": str(request.url.path),
            },
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        """Log and mask any unexpected error."""
        logger.error("Unhandled exception: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "Internal Server Error",
                "message": "An unexpected error occurred. Please try again later.",
                "type": type(exc).__name__,
            },
        )

def _register_routes(app: FastAPI) -> None:
    """Register root/observability endpoints and feature routers."""

    @app.get("/", tags=["root"])
    async def root():
        """Root endpoint - API information."""
        return {
            "name": API_TITLE,
            "version": settings.VERSION,
            "status": "operational",
            "description": "Medical NLP API for Nigerian Healthcare",
            "documentation": "/docs",
            "health": "/health",
            "endpoints": {
                "medical": f"{settings.API_PREFIX}/medical",
                "health_check": "/health",
                "metrics": "/metrics",
            },
        }

    @app.get("/health", tags=["health"])
    async def health():
        """Health check endpoint for load balancers and monitoring."""
        health_status = check_dependencies_health()
        all_healthy = all(
            not str(component_status).startswith(_UNHEALTHY_MARKER)
            for component_status in health_status.values()
        )
        return {
            "status": "healthy" if all_healthy else "degraded",
            "timestamp": time.time(),
            "environment": settings.ENVIRONMENT,
            "components": health_status,
            "version": settings.VERSION,
        }

    @app.get("/metrics", tags=["monitoring"])
    async def metrics():
        """Basic metrics endpoint. Use Prometheus or similar in production."""
        return {
            "uptime_seconds": round(time.monotonic() - _STARTED_AT, 3),
            "environment": settings.ENVIRONMENT,
            "llm_enabled": settings.ENABLE_LLM,
            "cache_enabled": settings.ENABLE_CACHE,
            "api_version": settings.VERSION,
        }

    app.include_router(medical_router, prefix=settings.API_PREFIX, tags=["medical"])

_STARTED_AT = time.monotonic()

def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    _configure_logging()

    app = FastAPI(
        title=API_TITLE,
        description=API_DESCRIPTION,
        version=settings.VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        openapi_tags=API_TAGS,
        lifespan=lifespan,
    )

    _register_middleware(app)
    _register_exception_handlers(app)
    _register_routes(app)
    return app

app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
        access_log=True,
        workers=1 if settings.DEBUG else settings.WORKERS,
    )
