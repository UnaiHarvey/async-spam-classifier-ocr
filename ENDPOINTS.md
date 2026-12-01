# Endpoints

## Backend (port 8000)

### GET /health
Service status.

**Response 200**
```json
{"status": "ok"}
```

---

### GET /users
List of users.

**Response 200**
```json
[{"id": 1, "username": "alice"}, {"id": 2, "username": "bob"}]
```

---

### GET /users/by-username/{username}
Finds a user by username. Used by the frontend to resolve the username to an ID before creating a message.

**Response 200**
```json
{"id": 1, "username": "alice", "email": "alice@example.com"}
```

**Response 404**: user not found.

---

### GET /users/{user_id}
User details by ID.

**Response 200**
```json
{"id": 1, "username": "alice", "email": "alice@example.com"}
```

**Response 404**: user not found.

---

### GET /users/{user_id}/messages
A user's messages with their classification status.

**Response 200**
```json
[{"id": 1, "subject": "Offer", "body": "...", "user_id": 1, "status": "completed", "label": "spam", "score": 0.98, "extracted_text": null}]
```

---

### POST /messages
Creates a text message and queues its classification.

**Body**
```json
{"subject": "Hello", "body": "Message body", "user_id": 1}
```

For client-side classification (spam frontend), add:
```json
{"subject": "Hello", "body": "...", "user_id": 1, "classify": false, "label": "spam", "score": 0.91}
```

**Response 201 (classify=true)**
```json
{"id": 5, "subject": "Hello", "task_id": "uuid-...", "status": "pending", "label": null, "score": null}
```

**Response 201 (classify=false)**
```json
{"id": 6, "subject": "Hello", "task_id": null, "status": "completed", "label": "spam", "score": 0.91}
```

---

### POST /messages/from-image
Creates a message from an image. The worker runs OCR and then spam classification.

**Body** multipart/form-data:
- `subject` (str)
- `user_id` (int)
- `image` (File)

**Response 201**
```json
{"id": 7, "subject": "...", "task_id": "uuid-...", "status": "pending"}
```

---

### GET /messages
Lists all messages with their classification status.

**Response 200**
```json
[{"id": 1, "subject": "...", "body": "...", "user_id": 1, "created_at": "2026-04-29T10:00:00", "status": "completed", "label": "ham", "score": 0.97, "task_id": "uuid-...", "extracted_text": null}]
```

---

### GET /messages/{message_id}
Message details. Same structure as an item of `GET /messages`.

**Response 404**: message not found.

---

### GET /messages/spam
Messages with `label=spam`.

**Response 200**: list with the same structure as `GET /messages`.

---

### GET /messages/ham
Messages with `label=ham`.

**Response 200**: list with the same structure as `GET /messages`.

---

### DELETE /messages/{message_id}
Deletes a message and its classification.

**Response 200**
```json
{"ok": true}
```

**Response 404**: message not found.

---

### POST /internal/callback
Internal endpoint. The worker calls it when a task finishes. Clients should not call it directly.

**Body**
```json
{"task_id": "uuid-...", "label": "spam", "score": 0.98, "extracted_text": "text extracted by OCR or null"}
```

If the worker failed, `label` and `score` are `null`. If `extracted_text` is not null, `Message.body` is updated too.

**Response 200**
```json
{"ok": true}
```

**Response 404**: task_id not found.

---

### POST /admin/messages/{message_id}/classify
Direct synchronous classification (skips the queue). Useful for debugging.

**Response 200**
```json
{"message_id": 1, "label": "ham", "score": 0.95, "status": "completed"}
```

**Response 404**: message not found.

---

## Inference service (port 8001)

### GET /health
**Response 200**
```json
{"status": "ok"}
```

---

### POST /tasks
Queues a classification task.

For text:
```json
{"text": "Text to classify", "callback_url": "http://backend:8000/internal/callback"}
```

For an image (base64):
```json
{"image_b64": "<base64>", "callback_url": "http://backend:8000/internal/callback"}
```

With an image, the worker runs OCR and then spam classification. With text, only spam classification.

**Response 202**
```json
{"task_id": "generated-uuid"}
```

**Response 422**: neither `text` nor `image_b64` present.

---

### POST /predict
Synchronous classification (no queue). Used by the backend admin endpoint.

**Body**
```json
{"text": "Text to classify"}
```

**Response 200**
```json
{"label": "spam", "score": 0.98}
```

**Response 503**: model not loaded yet.
