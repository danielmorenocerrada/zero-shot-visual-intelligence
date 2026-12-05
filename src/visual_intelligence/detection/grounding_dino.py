"""Load a local Grounding DINO checkpoint for object detection."""

from collections.abc import Sequence
from pathlib import Path
from typing import cast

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
        """Detect objects in one model call for a batch of image-prompt pairs.

        Parameters
        ----------
        images : sequence of PIL.Image.Image
            RGB images at their original sizes.
        prompts : sequence of str
            One prompt per image. Separate candidate categories with periods.

        Returns
        -------
        list of list of Detection
            Detections for each image, in input order.

        Raises
        ------
        ValueError
            If the numbers of images and prompts differ.
        """
        if len(images) != len(prompts):
            raise ValueError("Provide exactly one prompt per image.")
        if len(images) == 0:
            return []

        model_inputs = self._preprocess(images, prompts)
        outputs = self._forward(model_inputs)
        results = self._postprocess(outputs, images)
        return self._adapt_output(results)

    def _preprocess(
        self, images: Sequence[Image.Image], prompts: Sequence[str]
    ) -> BatchFeature:
        """Prepare RGB images and their text prompts for the model.

        Parameters
        ----------
        images : sequence of PIL.Image.Image
            RGB images at their original sizes.
        prompts : sequence of str
            One prompt per image. A final period is added when missing.

        Returns
        -------
        BatchFeature
            Batched PyTorch model inputs on the engine device.
        """
        formatted_prompts = []
        for prompt in prompts:
            prompt = prompt.rstrip()
            # A flat list of strings without periods is treated as labels for one image.
            formatted_prompts.append(prompt if prompt.endswith(".") else f"{prompt}.")

        model_inputs = self._processor(
            images=list(images),
            text=formatted_prompts,
            padding=True,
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

    def _adapt_output(
        self, results: Sequence[dict[str, torch.Tensor | list[str]]]
    ) -> list[list[Detection]]:
        """Convert processor results into detections in batch order.

        Parameters
        ----------
        results : sequence of dict
            Processor results with box and score tensors and decoded text labels.

        Returns
        -------
        list of list of Detection
            Standardized detections, including an empty list for each image
            without detections.
        """
        batch_detections = []
        for result in results:
            boxes = cast(torch.Tensor, result["boxes"]).tolist()
            scores = cast(torch.Tensor, result["scores"]).tolist()
            labels = cast(list[str], result["text_labels"])
            image_detections = []
            for box, score, label in zip(boxes, scores, labels, strict=True):
                x_min, y_min, x_max, y_max = box
                image_detections.append(
                    Detection(
                        bounding_box=(x_min, y_min, x_max, y_max),
                        category=label,
                        score=score,
                    )
                )
            batch_detections.append(image_detections)
        return batch_detections
