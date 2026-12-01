import logging
import os
from transformers import pipeline
import random

from .base import BaseApplicationModel

logger = logging.getLogger(__name__)

MODEL_REPO = os.getenv("MODEL_REPO", "mrm8488/bert-tiny-finetuned-sms-spam-detection")


class SpamFilterModel(BaseApplicationModel):
    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    @staticmethod
    def load():
        """
        Loads the spam classification model.
        - If the SPAM_MODEL environment variable is not "real", sets ready=True and
          returns without loading any model (dummy mode for development).
        - If SPAM_MODEL="real", loads the Hugging Face pipeline from MODEL_REPO
          and stores it in SpamFilterModel.session.
        - Always sets ready=True at the end (finally block), even if loading fails.
        - On error, logs it and carries on (predict falls back to dummy).
        """
        spam_model = os.getenv("SPAM_MODEL")

        try:
            if spam_model != "real":
                return

            SpamFilterModel.session = pipeline("text-classification", model=MODEL_REPO)
        except Exception as e:
            logger.error(f"Error loading model: {e}")
        finally:
            SpamFilterModel.ready = True

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @staticmethod
    def predict(text: str) -> dict:
        """
        Classifies the text and returns {"label": str, "score": float, "model": str}.
        - If not ready, calls load() first.
        - If session is not None (real model): calls session(text[:512]), normalises
          the label to "spam"/"ham" and returns label, score and model="real".
        - If session is None (dummy mode): returns a random label and score, model="dummy".
        """
        if not SpamFilterModel.ready:
            SpamFilterModel.load()

        if SpamFilterModel.session is not None:
            result = SpamFilterModel._infer(text)

            raw_label = result[0]["label"]
            score = result [0]["score"]
            label_normalization = {
                "LABEL_1": "spam",
                "LABEL_0": "ham"
            }

            return {
                "label": label_normalization[raw_label],
                "score": score,
                "model": "real"
            }
        
        else:
            label = random.choice(["spam", "ham"])
            score = random.random()
            return {
                "label": label,
                "score": score,
                "model": "dummy"
            }

    @staticmethod
    def _infer(text: str) -> list:
        return SpamFilterModel.session(text[:512])
