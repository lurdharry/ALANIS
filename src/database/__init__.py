"""Database initialization for Alanis Healthcare NLP System"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.config import settings
from .models import Base

DATABASE_URL = settings.DATABASE_URL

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
