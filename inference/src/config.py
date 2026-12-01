import os
from dotenv import load_dotenv

load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
HF_HOME = os.getenv("HF_HOME", "/tmp/hf_cache")
MODEL_REPO = os.getenv("MODEL_REPO", "mrm8488/bert-tiny-finetuned-sms-spam-detection")
OCR_MODEL_DIR = os.getenv("OCR_MODEL_DIR", "/models/ocr")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
