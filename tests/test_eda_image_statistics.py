"""Verify image statistics against controlled synthetic images."""

from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from PIL import Image

from eda.image_statistics import (
    IntensitySummary,
    render_image_statistics_report,
    summarize_image_statistics,
)


class ImageStatisticsTest(TestCase):
    """Cover stored geometry, pixel metrics, and failed input files."""

    def test_groups_geometry_and_summarizes_grayscale_metrics(self) -> None:
        """Group equivalent aspect ratios and identify files at metric extremes."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            high_contrast_path = directory / "black_and_white.png"
            uniform_path = directory / "gray.png"
            high_contrast = Image.new("L", (2, 1))
            high_contrast.putdata([0, 255])
            high_contrast.save(high_contrast_path)
            Image.new("RGB", (4, 2), (64, 64, 64)).save(uniform_path)

            report = summarize_image_statistics((high_contrast_path, uniform_path))

        self.assertEqual(report.resolution_counts, {(2, 1): 1, (4, 2): 1})
        self.assertEqual(report.aspect_ratio_counts, {Fraction(2, 1): 2})
        self.assertEqual(report.mode_channel_counts, {("L", 1): 1, ("RGB", 3): 1})
        self.assertEqual(report.images[0].brightness, 127.5)
        self.assertEqual(report.images[0].contrast, 127.5)
        self.assertEqual(
            report.brightness,
            IntensitySummary(64, uniform_path, 95.75, 127.5, high_contrast_path),
        )
        self.assertEqual(
            report.contrast,
            IntensitySummary(0, uniform_path, 63.75, 127.5, high_contrast_path),
        )
        html = render_image_statistics_report(report)
        self.assertIn("black_and_white.png", html)
        self.assertIn("gray.png", html)
        self.assertIn("RGB histogram", html)
        brightness_html, contrast_html = html.split("<h4>Contrast distribution</h4>")
        self.assertIn("<h4>Brightness distribution</h4>", brightness_html)
        self.assertIn("63.75–79.69: 1", brightness_html)
        self.assertIn("127.50–143.44: 1", brightness_html)
        self.assertIn("0.00–7.97: 1", contrast_html)
        self.assertIn("119.53–127.50: 1", contrast_html)

    def test_rgb_histogram_weights_each_image_equally(self) -> None:
        """Keep small and large images equally represented in the RGB bins."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            red_path = directory / "red.png"
            blue_path = directory / "blue.png"
            Image.new("RGB", (1, 1), "red").save(red_path)
            Image.new("RGB", (4, 4), "blue").save(blue_path)

            report = summarize_image_statistics((red_path, blue_path))

        expected_histogram = np.zeros((3, 256))
        expected_histogram[0, [0, 255]] = 0.5
        expected_histogram[1, 0] = 1.0
        expected_histogram[2, [0, 255]] = 0.5
        np.testing.assert_array_equal(report.rgb_histogram, expected_histogram)

    def test_composites_transparency_and_preserves_original_modes(self) -> None:
        """Composite alpha and palette transparency over white before measuring."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            alpha_path = directory / "alpha.png"
            palette_path = directory / "palette.png"
            Image.new("RGBA", (1, 1), (255, 0, 0, 0)).save(alpha_path)
            indexed = Image.new("P", (1, 1), 0)
            indexed.putpalette([0, 0, 255])
            indexed.save(palette_path, transparency=0)

            report = summarize_image_statistics((alpha_path, palette_path))

        self.assertEqual(report.mode_channel_counts, {("RGBA", 4): 1, ("P", 1): 1})
        self.assertEqual([image.brightness for image in report.images], [255, 255])
        expected_histogram = np.zeros((3, 256))
        expected_histogram[:, 255] = 1.0
        np.testing.assert_array_equal(report.rgb_histogram, expected_histogram)
        self.assertIn("239.06–255.00: 2", render_image_statistics_report(report))

    def test_measures_only_the_first_frame(self) -> None:
        """Use the first frame's dimensions and pixels for a multi-frame file."""
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "frames.tiff"
            first_frame = Image.new("L", (2, 1), 32)
            second_frame = Image.new("L", (1, 3), 255)
            first_frame.save(path, save_all=True, append_images=[second_frame])

            report = summarize_image_statistics((path,))

        self.assertEqual(report.resolution_counts, {(2, 1): 1})
        self.assertEqual(report.images[0].brightness, 32)

    def test_excludes_decode_failures_and_handles_empty_input(self) -> None:
        """Account for image decoding failures independently of valid statistics."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            unreadable_path = directory / "invalid & unreadable.bmp"
            Image.new("RGB", (8, 8)).save(unreadable_path)
            unreadable_path.write_bytes(unreadable_path.read_bytes()[:-20])
            with Image.open(unreadable_path) as unreadable:
                self.assertEqual(unreadable.size, (8, 8))
            readable_path = directory / "other.png"
            Image.new("L", (1, 1), 24).save(readable_path)

            partial_report = summarize_image_statistics(
                (unreadable_path, readable_path)
            )
            unreadable_report = summarize_image_statistics((unreadable_path,))

        self.assertEqual(partial_report.resolution_counts, {(1, 1): 1})
        self.assertEqual(partial_report.images[0].brightness, 24)
        self.assertEqual(partial_report.failures[0].path, unreadable_path)
        self.assertTrue(partial_report.failures[0].reason)
        partial_html = render_image_statistics_report(partial_report)
        self.assertIn("invalid &amp; unreadable.bmp", partial_html)
        for report in (unreadable_report, summarize_image_statistics(())):
            self.assertEqual(report.images, ())
            self.assertIsNone(report.brightness)
            self.assertIsNone(report.contrast)
            self.assertIsNone(report.rgb_histogram)
            html = render_image_statistics_report(report)
            self.assertIn("No images could be analyzed.", html)
            self.assertNotIn("Brightness distribution", html)
            self.assertNotIn("Contrast distribution", html)
