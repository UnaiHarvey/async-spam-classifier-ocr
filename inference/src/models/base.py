from typing import Any
from abc import ABC, abstractmethod


class BaseApplicationModel(ABC):
    ready: bool = False
    session: None | Any = None

    @staticmethod
    @abstractmethod
    def load():
        """
        Loads the model into memory and sets ready=True when done.
        Depending on the model, it downloads from Hugging Face or loads local ONNX files.
        If the files do not exist, it must still set ready=True (without raising).
        """

    @staticmethod
    @abstractmethod
    def predict(*args, **kwargs) -> Any:
        """
        Runs inference and returns a dict with at least the keys "label" and "score".
        If the model is not loaded, it must call load() before inferring.
        """
