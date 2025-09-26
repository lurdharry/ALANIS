# init_db.py
from src.database import engine, Base
from src.database.models import *  # Import all models

# Create all tables
Base.metadata.create_all(bind=engine)
print("✅ Database tables created successfully!")
