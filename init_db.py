from src.database import engine, Base
from src.database.models import *

Base.metadata.create_all(bind=engine)
print("Database tables created successfully!")
