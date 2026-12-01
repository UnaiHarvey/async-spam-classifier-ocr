# Weight: 2.5
import pytest
from db import Classification, Message


def test_callback_updates_classification(client, session):
    msg = Message(subject="Test", body="Win big", user_id=1)
    session.add(msg)
    session.flush()
    clf = Classification(
        message_id=msg.id, task_id="callback-task-123", status="pending"
    )
    session.add(clf)
    session.commit()

    r = client.post(
        "/internal/callback",
        json={
            "task_id": "callback-task-123",
            "label": "spam",
            "score": 0.97,
        },
    )
    assert r.status_code == 200

    session.refresh(clf)
    assert clf.label == "spam"
    assert clf.score == pytest.approx(0.97)
    assert clf.status == "completed"


def test_callback_unknown_task(client):
    r = client.post(
        "/internal/callback",
        json={
            "task_id": "unknown-task",
            "label": "spam",
            "score": 0.9,
        },
    )
    assert r.status_code == 404


def test_callback_failed_classification(client, session):
    msg = Message(subject="Test2", body="Hello", user_id=1)
    session.add(msg)
    session.flush()
    clf = Classification(message_id=msg.id, task_id="fail-task-456", status="pending")
    session.add(clf)
    session.commit()

    r = client.post(
        "/internal/callback",
        json={
            "task_id": "fail-task-456",
            "label": None,
            "score": None,
        },
    )
    assert r.status_code == 200

    session.refresh(clf)
    assert clf.status == "failed"
    assert clf.label is None


def test_callback_with_extracted_text(client, session):
    msg = Message(subject="Image test", body="", user_id=1)
    session.add(msg)
    session.flush()
    clf = Classification(message_id=msg.id, task_id="ocr-task-789", status="pending")
    session.add(clf)
    session.commit()

    r = client.post(
        "/internal/callback",
        json={
            "task_id": "ocr-task-789",
            "label": "spam",
            "score": 0.92,
            "extracted_text": "Win a free prize now!",
        },
    )
    assert r.status_code == 200

    session.refresh(clf)
    assert clf.extracted_text == "Win a free prize now!"
    assert clf.status == "completed"

    session.refresh(msg)
    assert msg.body == "Win a free prize now!"
