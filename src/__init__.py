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

__all__ = [
    "preprocessing",
    "entity_extraction",
    "clinical_nlp",
    "api",
    "config"
]

import logging
import sys

def setup_logging(level=logging.INFO):
    """Setup logging configuration for the Alanis package"""

    logger = logging.getLogger('alanis')
    logger.setLevel(level)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(formatter)

    logger.addHandler(console_handler)

    return logger

logger = setup_logging()
