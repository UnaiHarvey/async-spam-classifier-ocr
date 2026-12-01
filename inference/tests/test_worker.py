import json
import threading
import pytest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch


class CallbackCapture(BaseHTTPRequestHandler):
    received: list = []

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(length))
        CallbackCapture.received.append(body)
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def callback_server():
    CallbackCapture.received = []
    server = HTTPServer(("127.0.0.1", 0), CallbackCapture)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()


def test_worker_calls_callback_on_success(callback_server):
    from tasks import process_message
    from models.spam_classifier import SpamFilterModel
    from models.ocr import OcrModel

    with patch.object(SpamFilterModel, "predict", return_value={"label": "spam", "score": 0.99}), \
         patch.object(OcrModel, "predict", return_value=""):
        process_message("Win a prize!", None, "task-abc", callback_server)

    assert len(CallbackCapture.received) == 1
    payload = CallbackCapture.received[0]
    assert payload["task_id"] == "task-abc"
    assert payload["label"] == "spam"
    assert payload["score"] == pytest.approx(0.99)
    assert payload["extracted_text"] is None


def test_worker_calls_callback_on_error(callback_server):
    from tasks import process_message
    from models.spam_classifier import SpamFilterModel
    from models.ocr import OcrModel

    with patch.object(SpamFilterModel, "predict", side_effect=RuntimeError("Model failure")), \
         patch.object(OcrModel, "predict", return_value=""):
        with pytest.raises(RuntimeError):
            process_message("text", None, "task-err", callback_server)

    assert len(CallbackCapture.received) == 1
    payload = CallbackCapture.received[0]
    assert payload["task_id"] == "task-err"
    assert payload["label"] is None
    assert payload["score"] is None


def test_worker_callback_contains_task_id(callback_server):
    from tasks import process_message
    from models.spam_classifier import SpamFilterModel
    from models.ocr import OcrModel

    with patch.object(SpamFilterModel, "predict", return_value={"label": "ham", "score": 0.95}), \
         patch.object(OcrModel, "predict", return_value=""):
        process_message("Hello friend", None, "my-task-id", callback_server)

    assert CallbackCapture.received[0]["task_id"] == "my-task-id"


def test_worker_ocr_pipeline(callback_server):
    import base64
    from io import BytesIO
    from PIL import Image
    from tasks import process_message
    from models.spam_classifier import SpamFilterModel
    from models.ocr import OcrModel

    img = Image.new("RGB", (100, 30), color=(255, 255, 255))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    image_b64 = base64.b64encode(buf.getvalue()).decode()

    with patch.object(SpamFilterModel, "predict", return_value={"label": "ham", "score": 0.88}), \
         patch.object(OcrModel, "predict", return_value="extracted text from image"):
        process_message(text=None, image_b64=image_b64, task_id="img-task-1", callback_url=callback_server)

    assert len(CallbackCapture.received) == 1
    payload = CallbackCapture.received[0]
    assert payload["task_id"] == "img-task-1"
    assert payload["label"] == "ham"
    assert payload["extracted_text"] == "extracted text from image"


def test_worker_text_only_no_ocr(callback_server):
    from tasks import process_message
    from models.spam_classifier import SpamFilterModel
    from models.ocr import OcrModel

    with patch.object(SpamFilterModel, "predict", return_value={"label": "spam", "score": 0.97}) as mock_spam, \
         patch.object(OcrModel, "predict", return_value="") as mock_ocr:
        process_message(text="Win a prize!", image_b64=None, task_id="text-task-2", callback_url=callback_server)

    mock_ocr.assert_not_called()
    assert CallbackCapture.received[0]["extracted_text"] is None
