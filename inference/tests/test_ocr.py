import io
import pytest
from unittest.mock import MagicMock, patch
from PIL import Image


def _make_fake_image_bytes() -> bytes:
    img = Image.new("RGB", (200, 50), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_ocr_predict_returns_string(monkeypatch):
    from models.ocr import OcrModel

    monkeypatch.setattr(OcrModel, "ready", True)
    monkeypatch.setattr(OcrModel, "session", {"detection": MagicMock(), "recognition": MagicMock()})

    with patch.object(OcrModel, "_run_pipeline", return_value="hello world"):
        result = OcrModel.predict(_make_fake_image_bytes())

    assert result == "hello world"


def test_ocr_predict_returns_empty_on_pipeline_error(monkeypatch):
    from models.ocr import OcrModel

    monkeypatch.setattr(OcrModel, "ready", True)
    monkeypatch.setattr(OcrModel, "session", {"detection": MagicMock(), "recognition": MagicMock()})

    with patch.object(OcrModel, "_run_pipeline", side_effect=Exception("pipeline failed")):
        result = OcrModel.predict(_make_fake_image_bytes())

    assert result == ""


def test_ocr_predict_raises_when_session_none(monkeypatch):
    from models.ocr import OcrModel

    monkeypatch.setattr(OcrModel, "ready", True)
    monkeypatch.setattr(OcrModel, "session", None)

    with pytest.raises(ValueError):
        OcrModel.predict(_make_fake_image_bytes())


def test_ocr_load_missing_dir(monkeypatch):
    from models.ocr import OcrModel

    monkeypatch.setattr(OcrModel, "ready", False)
    monkeypatch.setattr(OcrModel, "session", None)
    monkeypatch.setattr(OcrModel, "model_dir", "/nonexistent/path")

    OcrModel.load()

    assert OcrModel.ready is True


def test_ocr_predict_calls_load_when_not_ready(monkeypatch):
    from models.ocr import OcrModel

    load_called = []

    def fake_load():
        load_called.append(True)
        OcrModel.ready = True
        OcrModel.session = {"detection": MagicMock(), "recognition": MagicMock()}

    monkeypatch.setattr(OcrModel, "ready", False)
    monkeypatch.setattr(OcrModel, "session", None)
    monkeypatch.setattr(OcrModel, "load", staticmethod(fake_load))

    with patch.object(OcrModel, "_run_pipeline", return_value="text"):
        OcrModel.predict(_make_fake_image_bytes())

    assert len(load_called) == 1
