"""Run single-image detection from a local image path."""

from pathlib import Path

from PIL import Image

from .base import InferenceEngine
from .schemas import Detection


class Predictor:
    """Load images for a ready-to-use detection engine."""

    def __init__(self, engine: InferenceEngine) -> None:
        """Store the initialized engine that will perform detection."""
        self._engine = engine

    def predict(self, image_path: str | Path, prompt: str) -> list[Detection]:
        """Load an image as RGB and detect objects described by a prompt.

        Parameters
        ----------
        image_path : str or pathlib.Path
            Path to a local image file.
        prompt : str
            Text describing the objects to detect.

        Returns
        -------
        list of Detection
            Detections returned by the engine for the loaded image.

        Raises
        ------
        FileNotFoundError
            If the image path does not exist.
        PIL.UnidentifiedImageError
            If Pillow cannot identify the image file.
        """
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
        return self._engine.predict(image, prompt)
