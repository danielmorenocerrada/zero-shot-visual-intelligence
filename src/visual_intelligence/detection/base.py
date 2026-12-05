"""Define the interface for text-prompted object detection engines."""

from abc import ABC, abstractmethod

from PIL import Image

from .schemas import Detection


class InferenceEngine(ABC):
    """Define the prediction contract for a ready-to-use detection engine."""

    @abstractmethod
    def predict(self, image: Image.Image, prompt: str) -> list[Detection]:
        """Detect objects described by a text prompt.

        Parameters
        ----------
        image : PIL.Image.Image
            Input image in RGB mode at its original size.
        prompt : str
            Text describing the objects to detect.

        Returns
        -------
        list of Detection
            Detected objects, or an empty list if no objects are detected.
        """
