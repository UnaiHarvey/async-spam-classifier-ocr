import base64


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_enqueue_text_returns_task_id(client, mock_celery_delay):
    r = client.post("/tasks", json={
        "text": "Congratulations! You won a prize!",
        "callback_url": "http://backend:8000/internal/callback",
    })
    assert r.status_code == 202
    data = r.json()
    assert "task_id" in data
    assert len(data["task_id"]) > 0


def test_enqueue_image_returns_task_id(client, mock_celery_delay):
    fake_b64 = base64.b64encode(b"fake-image").decode()
    r = client.post("/tasks", json={
        "image_b64": fake_b64,
        "callback_url": "http://backend:8000/internal/callback",
    })
    assert r.status_code == 202
    assert "task_id" in r.json()


def test_enqueue_passes_correct_args_to_celery(client, mock_celery_delay):
    r = client.post("/tasks", json={
        "text": "hello world",
        "callback_url": "http://backend:8000/internal/callback",
    })
    task_id = r.json()["task_id"]
    assert len(mock_celery_delay) == 1
    assert mock_celery_delay[0]["task_id"] == task_id
    assert mock_celery_delay[0]["text"] == "hello world"
    assert mock_celery_delay[0]["callback_url"] == "http://backend:8000/internal/callback"


def test_enqueue_empty_body_returns_422(client, mock_celery_delay):
    r = client.post("/tasks", json={"callback_url": "http://backend:8000/internal/callback"})
    assert r.status_code == 422


def test_predict_returns_503_when_model_not_ready(client, monkeypatch):
    from models.spam_classifier import SpamFilterModel

    monkeypatch.setattr(SpamFilterModel, "ready", False)
    r = client.post("/predict", json={"text": "test"})
    assert r.status_code == 503
