import os

os.environ.setdefault("DB_URL", "sqlite://")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine
from main import app

from db import get_session, User


@pytest.fixture(name="session")
def session_fixture():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        u1 = User(id=1, username="alice", email="alice@example.com", password_hash="x")
        u2 = User(id=2, username="bob", email="bob@example.com", password_hash="x")
        session.add(u1)
        session.add(u2)
        session.commit()
        yield session


@pytest.fixture(name="client")
def client_fixture(session: Session):
    def override_session():
        yield session

    app.dependency_overrides[get_session] = override_session
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture(name="mock_enqueue")
def mock_enqueue_fixture(monkeypatch):
    monkeypatch.setattr(
        "services.classification.enqueue_classification",
        lambda text: "test-task-id-123",
    )


@pytest.fixture(name="mock_enqueue_image")
def mock_enqueue_image_fixture(monkeypatch):
    monkeypatch.setattr(
        "services.classification.enqueue_image_classification",
        lambda image_b64: "test-image-task-id-456",
    )


@pytest.fixture(name="mock_classify_sync")
def mock_classify_sync_fixture(monkeypatch):
    monkeypatch.setattr(
        "services.classification.classify_sync",
        lambda text: {"label": "ham", "score": 0.95},
    )
