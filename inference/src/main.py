import uuid
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from models import SpamFilterModel
from tasks import process_message

app = FastAPI()


class TaskRequest(BaseModel):
    text: Optional[str] = None
    image_b64: Optional[str] = None
    callback_url: str


class ClassifyRequest(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tasks", status_code=202)
def enqueue_task(body: TaskRequest):
    if not body.text and not body.image_b64:
        raise HTTPException(status_code=422, detail="text or image_b64 required")
    task_id = str(uuid.uuid4())
    process_message.delay(body.text, body.image_b64, task_id, body.callback_url)  # type: ignore[attr-defined]
    return {"task_id": task_id}


@app.post("/predict")
def classify_sync(body: ClassifyRequest):
    if not SpamFilterModel.ready:
        raise HTTPException(status_code=503, detail="Model not ready")
    return SpamFilterModel.predict(body.text)
