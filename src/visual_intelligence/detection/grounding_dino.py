"""Load a local Grounding DINO checkpoint for object detection."""

from collections.abc import Sequence
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from transformers.feature_extraction_utils import BatchFeature
from transformers.models.grounding_dino.modeling_grounding_dino import (
    GroundingDinoObjectDetectionOutput,
)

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

    def predict_batch(
        self, images: Sequence[Image.Image], prompts: Sequence[str]
    ) -> list[list[Detection]]:
        """Raise until Grounding DINO batch prediction is implemented."""
        raise NotImplementedError("Grounding DINO prediction is not implemented yet.")

    def _preprocess(self, image: Image.Image, prompt: str) -> BatchFeature:
        """Prepare a single RGB image and text prompt for the model.

        Parameters
        ----------
        image : PIL.Image.Image
            RGB image at its original size.
        prompt : str
            Text passed to the processor as supplied. Separate candidate
            categories with periods, for example ``apple. banana.``.

        Returns
        -------
        BatchFeature
            PyTorch model inputs on the engine device with a batch size of one.
        """
        model_inputs = self._processor(
            images=image,
            text=prompt,
            return_tensors="pt",
        )
        return model_inputs.to(self._device)

    @torch.inference_mode()
    def _forward(
        self, model_inputs: BatchFeature
    ) -> GroundingDinoObjectDetectionOutput:
        """Run Grounding DINO on a preprocessed image and prompt.

        Parameters
        ----------
        model_inputs : BatchFeature
            Preprocessed image and text tensors on the engine device.

        Returns
        -------
        GroundingDinoObjectDetectionOutput
            Raw model output, including classification logits and box proposals.
        """
        return self._model(**model_inputs, return_dict=True)

    def _postprocess(
        self,
        outputs: GroundingDinoObjectDetectionOutput,
        images: Sequence[Image.Image],
    ) -> list[dict[str, torch.Tensor | list[str]]]:
        """Filter proposals, decode labels, and scale boxes for the batch.

        Parameters
        ----------
        outputs : GroundingDinoObjectDetectionOutput
            Raw model output for the batch, including input token IDs.
        images : sequence of PIL.Image.Image
            Images at their original sizes, in model input order.

        Returns
        -------
        list of dict
            Processor results in input order, including scores, text labels,
            and boxes in original-image pixels in ``xyxy`` format. Images
            without detections have empty fields at their original positions.
        """
        target_sizes = [(image.height, image.width) for image in images]
        return self._processor.post_process_grounded_object_detection(
            outputs,
            target_sizes=target_sizes,
        )
