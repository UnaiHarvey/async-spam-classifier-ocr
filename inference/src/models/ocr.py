import io
import logging
import os

import numpy as np
from PIL import Image
from onnxruntime import InferenceSession

from .base import BaseApplicationModel
from .ocr_postprocessor import DBPostProcess

logger = logging.getLogger(__name__)

# Preprocessing constants
DET_SIZE = 640
REC_HEIGHT = 48


class OcrModel(BaseApplicationModel):
    model_dir: None | str = os.getenv("OCR_MODEL_DIR")
    vocab: list[str] = []
    _db = DBPostProcess()

    # ------------------------------------------------------------------
    # Model and vocabulary loading
    # ------------------------------------------------------------------

    @staticmethod
    def load():
        """
        Loads the ONNX detection (det.onnx) and recognition (rec.onnx) models
        and the vocabulary (vocab.txt) from OcrModel.model_dir.
        - If any file is missing, logs a warning and sets ready=True
          without raising (the model is left without a session).
        - session is a dict {"detection": InferenceSession, "recognition": InferenceSession}.
        - vocab is a list where index 0 is "blank" (CTC token).
        """
        det_path = os.path.join(OcrModel.model_dir, "det.onnx")
        rec_path = os.path.join(OcrModel.model_dir, "rec.onnx")
        vocab_path = os.path.join(OcrModel.model_dir, "vocab.txt")

        if not os.path.exists(det_path) or not os.path.exists(rec_path) or not os.path.exists(vocab_path):
            logger.warning("OCR model files not found")
            OcrModel.ready = True
            return

        OcrModel.session = {
            "detection": InferenceSession(det_path),
            "recognition": InferenceSession(rec_path)
        }

        OcrModel.vocab.append("blank")
        with open(vocab_path, "r", encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    OcrModel.vocab.append(l.strip())

        OcrModel.ready = True
        return

    @staticmethod
    def predict(image_bytes: bytes) -> str:
        """
        Runs the full OCR pipeline on image_bytes and returns the extracted text.
        - If the model is not ready (ready=False), calls load() first.
        - If session is None, raises ValueError.
        - If inference fails, returns "".
        """
        if not OcrModel.ready:
            OcrModel.load()

        if OcrModel.session is None:
            raise ValueError("OCR session is not available")
        
        try:
            return OcrModel._run_pipeline(image_bytes)
        except Exception as e:
            logger.error(f"OCR pipeline failed: {e}")
            return ""

    # ------------------------------------------------------------------
    # Inference pipeline
    # ------------------------------------------------------------------

    @staticmethod
    def _run_pipeline(image_bytes: bytes) -> str:
        """
        Full pipeline:
          1. Open the image and convert it to RGB.
          2. Preprocess for detection (_preprocess_det) and run _infer_detection.
          3. Call OcrModel._db(det_out, shape) to get the text boxes.
          4. For each box (top to bottom, left to right):
               - Crop the region (_crop_region).
               - Preprocess for recognition (_preprocess_rec).
               - Run _infer_recognition and decode (_decode_rec_output).
          5. Join the texts with spaces and return the result.
        """
        # 1. Open the image and convert it to RGB.
        logger.info("Running OCR pipeline")
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        logger.debug("Image size: %s", image.size)
        img_array = np.array(image, dtype=np.float32)
        
        det_input = OcrModel._preprocess_det(img_array)
        det_out = OcrModel._infer_detection(det_input)

        shape = (img_array.shape[0], img_array.shape[1])
        boxes, _ = OcrModel._db(det_out, shape)

        texts = []
        for box in boxes:
            crop = OcrModel._crop_region(image, box)
            rec_input = OcrModel._preprocess_rec(crop)
            rec_out = OcrModel._infer_recognition(rec_input)
            text = OcrModel._decode_rec_output(rec_out)
            if text:
                texts.append(text)
        
        full_text = " ".join(texts)
        return full_text

    @staticmethod
    def _infer_detection(input_tensor: np.ndarray) -> np.ndarray:
        """Runs the detection session and returns the probability map."""

        session = OcrModel.session["detection"]
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: input_tensor})
        return outputs[0]

    @staticmethod
    def _infer_recognition(input_tensor: np.ndarray) -> np.ndarray:
        """Runs the recognition session and returns the logits tensor."""

        session = OcrModel.session["recognition"]
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: input_tensor})
        return outputs[0]


    # ------------------------------------------------------------------
    # Preprocessing and postprocessing
    # ------------------------------------------------------------------

    @staticmethod
    def _preprocess_det(img: np.ndarray) -> np.ndarray:
        resized = np.array(
            Image.fromarray(img.astype(np.uint8)).resize((DET_SIZE, DET_SIZE)),
            dtype=np.float32,
        )
        resized = resized / 255.0
        return resized.transpose(2, 0, 1)[np.newaxis].astype(np.float32)

    @staticmethod
    def _preprocess_rec(crop: Image.Image) -> np.ndarray:
        w = max(1, int(crop.width * REC_HEIGHT / max(crop.height, 1)))
        resized = crop.resize((w, REC_HEIGHT)).convert("RGB")
        arr = np.array(resized, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        return arr.transpose(2, 0, 1)[np.newaxis].astype(np.float32)

    @staticmethod
    def _crop_region(image: Image.Image, box: np.ndarray) -> Image.Image:
        xs = box[:, 0]
        ys = box[:, 1]
        return image.crop((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))

    @staticmethod
    def _decode_rec_output(rec_out: np.ndarray) -> str:
        if rec_out.ndim != 3 or not OcrModel.vocab:
            return ""
        # CTC decoding: argmax per timestep, collapse repeats, remove blanks
        indices = rec_out[0].argmax(axis=-1)
        chars = []
        prev = -1
        for idx in indices:
            if idx != prev:
                if idx != 0 and idx < len(OcrModel.vocab):
                    chars.append(OcrModel.vocab[idx])
                prev = idx
        return "".join(chars).strip()
