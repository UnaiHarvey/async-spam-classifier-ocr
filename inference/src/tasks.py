from celery import Celery
from celery.signals import worker_ready
from config import REDIS_URL
import base64
import requests

from models.ocr import OcrModel
from models import SpamFilterModel

app = Celery("inference", broker=REDIS_URL)

@worker_ready.connect
def load_models(**kwargs):
    OcrModel.load()
    SpamFilterModel.load()


@app.task(name="inference.process_message")
def process_message(text, image_b64, task_id: str, callback_url: str):
    extracted_text = None

    try:
        if image_b64 is not None:
            image_bytes = base64.b64decode(image_b64)
            extracted_text = OcrModel.predict(image_bytes)

            if extracted_text:
                input_text = extracted_text
            else:
                input_text = ""
        
        else:
            input_text = text

        prediction = SpamFilterModel.predict(input_text)
        json = {
            "task_id": task_id,
            "label": prediction["label"],
            "score": prediction["score"],
            "extracted_text": extracted_text
        }

        requests.post(url = callback_url, json=json)

    except Exception:
        json = {
            "task_id": task_id,
            "label": None,
            "score": None,
            "extracted_text": extracted_text,
        }
        requests.post(url=callback_url, json=json)
        raise
