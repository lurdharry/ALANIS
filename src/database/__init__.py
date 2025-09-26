"""Database initialization for Alanis Healthcare NLP System"""

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from .models import Base


DATABASE_URL = os.getenv(
    "DATABASE_URL",
    ""
)

# Create PostgreSQL engine with basic settings
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    echo=False
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    """Get database session - FastAPI dependency"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Create all database tables"""
    Base.metadata.create_all(bind=engine)


__all__ = ['engine', 'SessionLocal', 'get_db', 'init_db', 'Base']
