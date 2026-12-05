"""Check Grounding DINO engine stages without loading model weights."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from PIL import Image
from transformers import GroundingDinoProcessor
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

    def test_postprocess_scales_boxes_and_preserves_empty_results(self) -> None:
        """Decode the batch with the processor's actual filtering and scaling."""
        raw_output = grounding_dino.GroundingDinoObjectDetectionOutput(
            logits=torch.tensor([[[-10.0, 10.0, -10.0]], [[-10.0, -10.0, -10.0]]]),
            pred_boxes=torch.tensor([[[0.5, 0.5, 0.5, 0.5]]] * 2),
            input_ids=torch.tensor([[101, 6207, 102], [101, 15212, 102]]),
        )

        with (
            TemporaryDirectory() as model_directory,
            patch.object(
                grounding_dino.AutoProcessor, "from_pretrained"
            ) as load_processor,
            patch.object(
                grounding_dino.AutoModelForZeroShotObjectDetection, "from_pretrained"
            ),
            Image.new("RGB", (40, 20)) as first_image,
            Image.new("RGB", (24, 48)) as second_image,
        ):
            processor = load_processor.return_value
            processor.batch_decode.side_effect = [["apple"], []]
            postprocess = GroundingDinoProcessor.post_process_grounded_object_detection
            processor.post_process_grounded_object_detection.side_effect = (
                postprocess.__get__(processor)
            )
            engine = grounding_dino.GroundingDINOEngine(
                Path(model_directory), device="cpu"
            )
            results = engine._postprocess(raw_output, [first_image, second_image])

        self.assertEqual(len(results), 2)
        torch.testing.assert_close(
            results[0]["boxes"], torch.tensor([[10.0, 5.0, 30.0, 15.0]])
        )
        self.assertEqual(results[0]["text_labels"], ["apple"])
        self.assertEqual(results[1]["boxes"].shape, (0, 4))
        self.assertEqual(results[1]["scores"].numel(), 0)
        self.assertEqual(results[1]["text_labels"], [])
