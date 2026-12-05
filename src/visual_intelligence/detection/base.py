"""Define the interface for text-prompted object detection engines."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from PIL import Image

from .schemas import Detection


class InferenceEngine(ABC):
    """Define the prediction contract for a ready-to-use detection engine."""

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
        return self.predict_batch([image], [prompt])[0]

    @abstractmethod
    def predict_batch(
        self, images: Sequence[Image.Image], prompts: Sequence[str]
    ) -> list[list[Detection]]:
        """Detect objects in a batch of images and their corresponding prompts.

        Parameters
        ----------
        images : sequence of PIL.Image.Image
            Input images in RGB mode at their original sizes.
        prompts : sequence of str
            One prompt per image, in the same order as ``images``.

        Returns
        -------
        list of list of Detection
            One list per input image, in input order. An image without
            detections has an empty list at its position.
        """
