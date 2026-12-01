import pytest
from unittest.mock import MagicMock


def test_predict_spam(monkeypatch):
    from models.spam_classifier import SpamFilterModel

    mock_pipeline = MagicMock(return_value=[{"label": "LABEL_1", "score": 0.99}])
    monkeypatch.setattr(SpamFilterModel, "session", mock_pipeline)
    monkeypatch.setattr(SpamFilterModel, "ready", True)

    result = SpamFilterModel.predict("Win a free prize!")
    assert result["label"] == "spam"
    assert result["score"] == pytest.approx(0.99)
    assert result["model"] == "real"


def test_predict_ham(monkeypatch):
    from models.spam_classifier import SpamFilterModel

    mock_pipeline = MagicMock(return_value=[{"label": "LABEL_0", "score": 0.98}])
    monkeypatch.setattr(SpamFilterModel, "session", mock_pipeline)
    monkeypatch.setattr(SpamFilterModel, "ready", True)

    result = SpamFilterModel.predict("Hey, are you free for lunch?")
    assert result["label"] == "ham"
    assert result["score"] == pytest.approx(0.98)


def test_predict_dummy_when_no_session(monkeypatch):
    from models.spam_classifier import SpamFilterModel

    monkeypatch.setattr(SpamFilterModel, "session", None)
    monkeypatch.setattr(SpamFilterModel, "ready", True)

    result = SpamFilterModel.predict("any text")
    assert result["label"] in ("spam", "ham")
    assert 0.0 <= result["score"] <= 1.0
    assert result["model"] == "dummy"


def test_predict_score_between_0_and_1(monkeypatch):
    from models.spam_classifier import SpamFilterModel

    mock_pipeline = MagicMock(return_value=[{"label": "LABEL_1", "score": 0.75}])
    monkeypatch.setattr(SpamFilterModel, "session", mock_pipeline)
    monkeypatch.setattr(SpamFilterModel, "ready", True)

    result = SpamFilterModel.predict("some text")
    assert 0.0 <= result["score"] <= 1.0


def test_load_dummy_mode(monkeypatch):
    from models.spam_classifier import SpamFilterModel

    monkeypatch.setenv("SPAM_MODEL", "dummy")
    monkeypatch.setattr(SpamFilterModel, "ready", False)
    monkeypatch.setattr(SpamFilterModel, "session", None)

    SpamFilterModel.load()

    assert SpamFilterModel.ready is True
    assert SpamFilterModel.session is None


def test_predict_calls_load_when_not_ready(monkeypatch):
    from models.spam_classifier import SpamFilterModel

    load_called = []

    def fake_load():
        load_called.append(True)
        SpamFilterModel.ready = True
        SpamFilterModel.session = None

    monkeypatch.setattr(SpamFilterModel, "ready", False)
    monkeypatch.setattr(SpamFilterModel, "load", staticmethod(fake_load))

    SpamFilterModel.predict("test")

    assert len(load_called) == 1
