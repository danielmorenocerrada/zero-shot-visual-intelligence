"""Check Grounding DINO engine stages without loading model weights."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from PIL import Image
from transformers.feature_extraction_utils import BatchFeature

from visual_intelligence.detection import grounding_dino


class GroundingDINOEngineTest(TestCase):
    """Verify how the engine uses the processor and model."""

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

    def test_forward_returns_raw_output_in_inference_mode(self) -> None:
        """Unpack the prepared inputs and preserve the model output."""
        input_ids = torch.tensor([[101, 102]])
        raw_output = grounding_dino.GroundingDinoObjectDetectionOutput()

        def run_model(
            **model_inputs: object,
        ) -> grounding_dino.GroundingDinoObjectDetectionOutput:
            """Verify the arguments and inference mode inside the model call."""
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertIs(model_inputs["input_ids"], input_ids)
            self.assertIs(model_inputs["return_dict"], True)
            return raw_output

        with (
            TemporaryDirectory() as model_directory,
            patch.object(grounding_dino.AutoProcessor, "from_pretrained"),
            patch.object(
                grounding_dino.AutoModelForZeroShotObjectDetection, "from_pretrained"
            ) as load_model,
        ):
            load_model.return_value.to.return_value.side_effect = run_model
            engine = grounding_dino.GroundingDINOEngine(
                Path(model_directory), device="cpu"
            )
            model_inputs = BatchFeature({"input_ids": input_ids})
            self.assertIs(engine._forward(model_inputs), raw_output)
