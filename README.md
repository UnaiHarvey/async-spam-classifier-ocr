# Async spam classification with OCR

An inbox backend that classifies messages as spam or ham in the background. Users send a text message or an image; the image is read with OCR and the text goes through a BERT spam classifier. Classification runs in a Celery worker, and the worker reports the result back to the backend through an HTTP callback.

Course project for *Software Engineering for Artificial Intelligence* (BSc in Artificial Intelligence Engineering, University of Alicante, 2025/2026). The course provided the project skeleton, the compiled frontend and the OCR models. I implemented the database models, the users, admin and callback endpoints, the Celery task, and the loading and inference of both models (spam classifier and ONNX OCR pipeline).

## Architecture

```
                 ┌──────────┐   POST /tasks    ┌───────────────┐   queue   ┌───────┐
 frontend ─────▶ │ backend  │ ───────────────▶ │ inference-api │ ────────▶ │ redis │
 (nginx)         │ FastAPI  │                  │    FastAPI    │           └───┬───┘
                 └────┬─────┘                  └───────────────┘               │
                      │  ▲                                                     ▼
                      │  │        POST /internal/callback            ┌──────────────────┐
                      │  └───────────────────────────────────────────│ inference-worker │
                      ▼                                              │ Celery: OCR+BERT │
                 ┌─────────┐                                         └──────────────────┘
                 │ MariaDB │
                 └─────────┘
```

1. The backend stores the message with a `pending` classification and sends the text or image to the inference API.
2. The inference API queues a Celery task in Redis and returns a `task_id` straight away.
3. The worker runs OCR if there is an image, classifies the text and posts `label`, `score` and `extracted_text` to the backend callback.
4. The callback updates the classification to `completed`, or to `failed` if the worker reported an error.

| Service | Role |
|---|---|
| `backend` | REST API for users, messages and classifications (FastAPI, SQLModel, MariaDB) |
| `inference-api` | Receives classification requests and queues them in Redis |
| `inference-worker` | Celery worker: OCR (ONNX Runtime) and spam detection (Hugging Face BERT) |
| `redis` | Celery broker |
| `mariadb` | Backend database |
| `frontend` | nginx serving the compiled frontend and proxying to the backend |

## Models

- **Spam:** [`mrm8488/bert-tiny-finetuned-sms-spam-detection`](https://huggingface.co/mrm8488/bert-tiny-finetuned-sms-spam-detection), downloaded on the worker's first start. With `SPAM_MODEL=dummy` (default in `.env.example`) the worker skips the download and returns random predictions, which is handy for development.
- **OCR:** a two-stage ONNX pipeline. A detection model finds text regions (DB post-processing) and a recognition model reads each region (CTC decoding). The model files were provided by the course and are not included in this repository. To enable OCR, place `det.onnx`, `rec.onnx` and `vocab.txt` in `models/ocr/`. Without them the worker still starts and OCR returns an empty string.

## Run it

You need Docker and Docker Compose.

```bash
cp .env.example .env
docker compose --profile dev up --build
```

```bash
curl http://localhost:8001/health
# {"status": "ok"}
```

The `prod` profile also starts the frontend at `http://localhost`. The full API is documented in [ENDPOINTS.md](ENDPOINTS.md).

## Tests

The tests use mocks, so they need neither Redis, MariaDB nor the models.

```bash
cd backend && pip install -r requirements.txt && python -m pytest tests/ -v
cd inference && pip install -r requirements.txt && python -m pytest tests/ -v
```

45 tests (23 backend, 22 inference) cover the endpoints, the callback flow, the Celery task and both models.

## Stack

Python, FastAPI, SQLModel, MariaDB, Celery, Redis, Hugging Face Transformers, ONNX Runtime, OpenCV, Docker Compose, pytest.
