import pytest
from fastapi.testclient import TestClient
from main import app


@pytest.fixture(name="client")
def client_fixture():
    with TestClient(app) as c:
        yield c


@pytest.fixture(name="mock_celery_delay")
def mock_celery_delay_fixture(monkeypatch):
    calls = []

    def fake_delay(text, image_b64, task_id, callback_url):
        calls.append({
            "text": text,
            "image_b64": image_b64,
            "task_id": task_id,
            "callback_url": callback_url,
        })

    monkeypatch.setattr("main.process_message.delay", fake_delay)
    return calls
