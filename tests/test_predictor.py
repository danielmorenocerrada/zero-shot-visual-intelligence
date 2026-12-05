"""Verify path-based detection with a substitute inference engine."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import create_autospec

from PIL import Image

from visual_intelligence.detection.base import InferenceEngine
from visual_intelligence.detection.predictor import Predictor
from visual_intelligence.detection.schemas import Detection


class PredictorTest(TestCase):
    """Exercise image loading and delegation through the public entry point."""

    def test_predict_loads_rgb_and_returns_engine_detections(self) -> None:
        """Convert a grayscale image while preserving its size and prompt."""
        detections = [Detection((0.0, 0.0, 3.0, 2.0), "apple", 0.9)]
        engine = create_autospec(InferenceEngine, instance=True)
        engine.predict.return_value = detections
        predictor = Predictor(engine)

        with TemporaryDirectory() as image_directory:
            image_path = Path(image_directory) / "image.png"
            with Image.new("L", (3, 2), 128) as image:
                image.save(image_path)
            result = predictor.predict(image_path, "apple.")

        engine.predict.assert_called_once()
        loaded_image, prompt = engine.predict.call_args.args
        self.assertEqual(loaded_image.mode, "RGB")
        self.assertEqual(loaded_image.size, (3, 2))
        self.assertEqual(loaded_image.getpixel((0, 0)), (128, 128, 128))
        self.assertEqual(prompt, "apple.")
        self.assertIs(result, detections)

    def test_missing_image_is_not_sent_to_the_engine(self) -> None:
        """Report a missing image before invoking inference."""
        engine = create_autospec(InferenceEngine, instance=True)
        predictor = Predictor(engine)

        with TemporaryDirectory() as image_directory:
            image_path = Path(image_directory) / "missing.png"
            with self.assertRaises(FileNotFoundError):
                predictor.predict(str(image_path), "apple.")

        engine.predict.assert_not_called()
