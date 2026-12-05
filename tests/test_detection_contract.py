"""Verify the shared contract without loading a detection model."""

from unittest import TestCase

from PIL import Image

from visual_intelligence.detection.base import InferenceEngine
from visual_intelligence.detection.schemas import Detection


class ExampleEngine(InferenceEngine):
    """Return a fixed detection for a matching prompt."""

    def __init__(self, detection: Detection) -> None:
        """Store the detection to return for its category."""
        self.detection = detection

    def predict(self, image: Image.Image, prompt: str) -> list[Detection]:
        """Return the configured detection for a matching prompt."""
        return [self.detection] if prompt == self.detection.category else []


class DetectionContractTest(TestCase):
    """Exercise the interface and its standardized output."""

    def test_predict_is_required(self) -> None:
        """Require concrete engines to implement prediction."""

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
