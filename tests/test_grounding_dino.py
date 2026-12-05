"""Check Grounding DINO preprocessing without loading model weights."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from PIL import Image
from transformers.feature_extraction_utils import BatchFeature

from visual_intelligence.detection import grounding_dino


class GroundingDINOPreprocessTest(TestCase):
    """Verify the inputs passed between the engine and processor."""

    def test_preprocess_preserves_prompt_and_moves_inputs_to_device(self) -> None:
        """Pass the image and prompt through and move the resulting batch."""
        batch = BatchFeature({"input_ids": torch.tensor([[101, 102]])})
        with (
            TemporaryDirectory() as model_directory,
            patch.object(
                grounding_dino.AutoProcessor, "from_pretrained"
            ) as load_processor,
            patch.object(
                grounding_dino.AutoModelForZeroShotObjectDetection, "from_pretrained"
            ),
            Image.new("RGB", (8, 8)) as image,
        ):
            load_processor.return_value.return_value = batch
            engine = grounding_dino.GroundingDINOEngine(
                Path(model_directory), device="cpu"
            )
            with patch.object(batch, "to", wraps=batch.to) as move_batch:
                model_inputs = engine._preprocess(image, "apple. banana.")

            load_processor.return_value.assert_called_once_with(
                images=image, text="apple. banana.", return_tensors="pt"
            )
            move_batch.assert_called_once_with(torch.device("cpu"))
            self.assertIs(model_inputs, batch)
