from db import Classification, Message


def test_create_message(client, mock_enqueue):
    r = client.post(
        "/messages", json={"subject": "Buy now", "body": "Win a prize", "user_id": 1}
    )
    assert r.status_code == 201
    data = r.json()
    assert data["status"] == "pending"
    assert data["task_id"] == "test-task-id-123"
    assert "id" in data


def test_list_messages(client, mock_enqueue):
    client.post("/messages", json={"subject": "Msg1", "body": "Body1", "user_id": 1})
    client.post("/messages", json={"subject": "Msg2", "body": "Body2", "user_id": 2})
    r = client.get("/messages")
    assert r.status_code == 200
    assert len(r.json()) == 2


def test_get_message(client, mock_enqueue):
    r = client.post("/messages", json={"subject": "Hi", "body": "Hello", "user_id": 1})
    msg_id = r.json()["id"]
    r2 = client.get(f"/messages/{msg_id}")
    assert r2.status_code == 200
    assert r2.json()["subject"] == "Hi"
    assert r2.json()["status"] == "pending"


def test_get_message_not_found(client):
    r = client.get("/messages/999")
    assert r.status_code == 404


def test_delete_message(client, mock_enqueue):
    r = client.post(
        "/messages", json={"subject": "Delete me", "body": "bye", "user_id": 1}
    )
    msg_id = r.json()["id"]
    r2 = client.delete(f"/messages/{msg_id}")
    assert r2.status_code == 200
    assert client.get(f"/messages/{msg_id}").status_code == 404


def test_list_spam(client, session):
    msg = Message(subject="Spam", body="Win!", user_id=1)
    session.add(msg)
    session.flush()
    clf = Classification(
        message_id=msg.id, task_id="t1", label="spam", score=0.99, status="completed"
    )
    session.add(clf)
    session.commit()
    r = client.get("/messages/spam")
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 1
    assert data[0]["label"] == "spam"


def test_list_ham(client, session):
    msg = Message(subject="Ham", body="Hello friend", user_id=1)
    session.add(msg)
    session.flush()
    clf = Classification(
        message_id=msg.id, task_id="t2", label="ham", score=0.98, status="completed"
    )
    session.add(clf)
    session.commit()
    r = client.get("/messages/ham")
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 1
    assert data[0]["label"] == "ham"


def test_create_message_from_image(client, mock_enqueue_image):
    import io

    fake_image = io.BytesIO(b"fake-image-bytes")
    r = client.post(
        "/messages/from-image",
        data={"subject": "Image msg", "user_id": "1"},
        files={"image": ("test.jpg", fake_image, "image/jpeg")},
    )
    assert r.status_code == 201
    data = r.json()
    assert data["status"] == "pending"
    assert "task_id" in data


def test_create_message_classify_false(client, session):
    r = client.post(
        "/messages",
        json={
            "subject": "Local classify",
            "body": "Win a prize",
            "user_id": 1,
            "classify": False,
            "label": "spam",
            "score": 0.91,
        },
    )
    assert r.status_code == 201
    data = r.json()
    assert data["status"] == "completed"
    assert data["label"] == "spam"
    assert data["task_id"] is None
