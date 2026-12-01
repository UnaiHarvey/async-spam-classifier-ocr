import os
from dotenv import load_dotenv

load_dotenv()

DB_URL = os.getenv("DB_URL", "sqlite:///./inbox.db")
INFERENCE_URL = os.getenv("INFERENCE_URL", "http://localhost:8001")
BACKEND_CALLBACK_URL = os.getenv("BACKEND_CALLBACK_URL", "http://localhost:8000/internal/callback")
