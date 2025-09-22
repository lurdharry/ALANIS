# src/__init__.py
"""
Clinical Data Processing System
============================
A medical NLP system designed for Nigerian healthcare communities

This package provides:
- Medical text preprocessing and cleaning
- Entity extraction for medications, conditions, symptoms
- Clinical report classification and triage
- LLM integration for AI-powered insights
- RESTful API for healthcare applications

Author: Lurdharry
Version: 1.0.0
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Lurdharry"
__email__ = "azeezhammed57@gmail.com"

# Package metadata
__all__ = [
    "preprocessing",
    "entity_extraction",
    "clinical_nlp",
    "api",
    "config"
]

# Optional: Package-level imports for convenience
from config.settings import settings

# Optional: Setup logging for the entire package
import logging
import sys

# Configure package-level logger


def setup_logging(level=logging.INFO):
    """Setup logging configuration for the Alanis package"""

    # Create logger
    logger = logging.getLogger('alanis')
    logger.setLevel(level)

    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(formatter)

    # Add handler to logger
    logger.addHandler(console_handler)

    return logger


# Initialize package logger
logger = setup_logging()
