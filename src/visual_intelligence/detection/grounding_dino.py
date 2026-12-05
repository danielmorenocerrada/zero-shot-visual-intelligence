"""Load a local Grounding DINO checkpoint for object detection."""

from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from .base import InferenceEngine
from .schemas import Detection


class GroundingDINOEngine(InferenceEngine):
    """Hold a Grounding DINO model and its matching processor."""

    def __init__(self, model_path: Path, *, device: str) -> None:
        """Load the processor and model once from a local checkpoint.

        Parameters
        ----------
        model_path : pathlib.Path
            Local directory containing the processor configuration, tokenizer,
            model configuration, and SafeTensors weights.
        device : str
            PyTorch device for the model, for example ``cpu`` or ``cuda:0``.

        Raises
        ------
        NotADirectoryError
            If the checkpoint path does not refer to a local directory.
        """
        if not model_path.is_dir():
            raise NotADirectoryError(model_path)

        self._device = torch.device(device)
        self._processor = AutoProcessor.from_pretrained(
            model_path,
            local_files_only=True,
        )
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_path,
            local_files_only=True,
            use_safetensors=True,
        ).to(self._device)

    def predict(self, image: Image.Image, prompt: str) -> list[Detection]:
        """Raise until Grounding DINO prediction is implemented."""
        raise NotImplementedError("Grounding DINO prediction is not implemented yet.")
