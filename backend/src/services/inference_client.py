import httpx
from config import INFERENCE_URL, BACKEND_CALLBACK_URL


def enqueue_classification(text: str) -> str:
    response = httpx.post(
        f"{INFERENCE_URL}/tasks",
        json={"text": text, "callback_url": BACKEND_CALLBACK_URL},
        timeout=10.0,
    )
    response.raise_for_status()
    return response.json()["task_id"]


def enqueue_image_classification(image_b64: str) -> str:
    response = httpx.post(
        f"{INFERENCE_URL}/tasks",
        json={"image_b64": image_b64, "callback_url": BACKEND_CALLBACK_URL},
        timeout=10.0,
    )
    response.raise_for_status()
    return response.json()["task_id"]


def classify_sync(text: str) -> dict:
    response = httpx.post(
        f"{INFERENCE_URL}/predict",
        json={"text": text},
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()
