# Weight: 1.5
import pytest
from db import Classification, Message


def test_admin_classify_sync(client, mock_classify_sync, session):
    msg = Message(subject="Direct", body="Classify me now", user_id=1)
    session.add(msg)
    session.flush()
    clf = Classification(message_id=msg.id, task_id="old-task", status="pending")
    session.add(clf)
    session.commit()

    r = client.post(f"/admin/messages/{msg.id}/classify")
    assert r.status_code == 200
    data = r.json()
    assert data["label"] == "ham"
    assert data["score"] == pytest.approx(0.95)
    assert data["status"] == "completed"


def test_admin_classify_updates_db(client, mock_classify_sync, session):
    msg = Message(subject="Update me", body="Hello world", user_id=1)
    session.add(msg)
    session.flush()
    clf = Classification(message_id=msg.id, task_id="t-admin", status="pending")
    session.add(clf)
    session.commit()

    client.post(f"/admin/messages/{msg.id}/classify")
    session.refresh(clf)
    assert clf.status == "completed"
    assert clf.label == "ham"


def test_admin_classify_not_found(client, mock_classify_sync):
    r = client.post("/admin/messages/9999/classify")
    assert r.status_code == 404
