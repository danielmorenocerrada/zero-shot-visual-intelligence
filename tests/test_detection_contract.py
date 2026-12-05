"""Verify the shared contract without loading a detection model."""

from collections.abc import Sequence
from unittest import TestCase

from PIL import Image

from visual_intelligence.detection.base import InferenceEngine
from visual_intelligence.detection.schemas import Detection


class ExampleEngine(InferenceEngine):
    """Return a fixed detection for a matching prompt."""

    def __init__(self, detection: Detection) -> None:
        """Store the detection to return for its category."""
        self.detection = detection

    def predict_batch(
        self, images: Sequence[Image.Image], prompts: Sequence[str]
    ) -> list[list[Detection]]:
        """Return detections for matching prompts in image order."""
        return [
            [self.detection] if prompt == self.detection.category else []
            for _, prompt in zip(images, prompts, strict=True)
        ]


class DetectionContractTest(TestCase):
    """Exercise the interface and its standardized output."""

    def test_predict_batch_is_required(self) -> None:
        """Require concrete engines to implement batch prediction."""

        class IncompleteEngine(InferenceEngine):
            """Represent an engine that omits prediction."""

        with self.assertRaises(TypeError):
            IncompleteEngine()

    def test_concrete_engine_can_define_its_own_constructor(self) -> None:
        """Allow engine-specific initialization and both prediction outcomes."""
        detection = Detection((0.0, 0.0, 4.0, 4.0), "apple", 0.9)
        engine = ExampleEngine(detection)

        with Image.new("RGB", (8, 8)) as image:
            self.assertEqual(engine.predict(image, "apple"), [detection])
            self.assertEqual(engine.predict(image, "pear"), [])

    def test_batch_keeps_a_result_for_each_image(self) -> None:
        """Keep empty results at their original positions in the batch."""
        detection = Detection((0.0, 0.0, 4.0, 4.0), "apple", 0.9)
        engine = ExampleEngine(detection)

        with Image.new("RGB", (8, 8)) as first_image:
            with Image.new("RGB", (16, 8)) as second_image:
                detections = engine.predict_batch(
                    [first_image, second_image], ["pear", "apple"]
                )

        self.assertEqual(detections, [[], [detection]])
