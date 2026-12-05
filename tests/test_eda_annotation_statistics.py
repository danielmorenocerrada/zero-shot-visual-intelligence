"""Verify annotation statistics and notebook integration with synthetic labels."""

import json
from math import hypot, nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from PIL import Image

from eda.annotation_statistics import (
    render_annotation_statistics_report,
    summarize_annotation_statistics,
)
from eda.image_statistics import summarize_image_statistics
from eda.integrity import validate_integrity
from eda.parsers.yolo_segmentation import read_yolo_segmentation


_RECTANGLE = "1 0 0 0.5 0 0.5 0.5 0 0.5"


class AnnotationStatisticsTest(TestCase):
    """Test geometry, pairwise overlap, and coverage through the public functions."""

    def test_mask_and_box_measurements_use_real_image_dimensions(self) -> None:
        """Measure a closed triangle on a rectangular image."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            Image.new("RGB", (200, 100)).save(directory / "triangle.png")
            (directory / "triangle.txt").write_text(
                "1 0.125 0.25 0.625 0.25 0.125 0.5 0.125 0.25", encoding="utf-8"
            )
            dataset = read_yolo_segmentation(directory)
            integrity = validate_integrity(dataset)
            image_statistics = summarize_image_statistics(dataset.discovery.image_paths)
            report = summarize_annotation_statistics(
                dataset, integrity, image_statistics
            )

        (instance,) = report.instances
        self.assertAlmostEqual(instance.relative_box_area, 0.125)
        self.assertAlmostEqual(instance.box_aspect_ratio, 4)
        self.assertAlmostEqual(instance.mask_area_px2, 1250)
        self.assertAlmostEqual(instance.relative_mask_area, 0.0625)
        self.assertAlmostEqual(instance.mask_perimeter_px, 125 + hypot(100, 25))
        self.assertEqual(instance.vertex_count, 3)
        self.assertAlmostEqual(instance.mask_box_fill, 0.5)
        self.assertEqual(report.center_heatmap[7][7], 1)
        self.assertEqual(sum(map(sum, report.center_heatmap)), 1)
        self.assertEqual(report.density, {1: 1})
        self.assertEqual(report.total_box_pairs, 0)
        self.assertIsNone(report.overlapping_pair_fraction)

    def test_overlap_counts_unordered_pairs_including_nonoverlaps(self) -> None:
        """Distinguish separated and touching boxes from positive IoU pairs."""
        pairs = {
            "partial": "1 0.25 0 0.75 0 0.75 0.5 0.25 0.5",
            "identical": "2" + _RECTANGLE[1:],
            "touching": "1 0.5 0 1 0 1 0.5 0.5 0.5",
            "separate": "1 0.75 0 1 0 1 0.5 0.75 0.5",
        }
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            for name, second_box in pairs.items():
                Image.new("RGB", (8, 8)).save(directory / f"{name}.png")
                (directory / f"{name}.txt").write_text(
                    f"{_RECTANGLE}\n{second_box}\n", encoding="utf-8"
                )
            dataset = read_yolo_segmentation(directory)
            report = summarize_annotation_statistics(
                dataset,
                validate_integrity(dataset),
                summarize_image_statistics(dataset.discovery.image_paths),
            )

        self.assertEqual(report.density, {2: 4})
        self.assertEqual(report.total_box_pairs, 4)
        self.assertEqual(report.overlapping_pair_fraction, 0.5)
        self.assertEqual(report.positive_iou_counts, (0, 0, 0, 1, 0, 0, 0, 0, 0, 1))
        html = render_annotation_statistics_report(report)
        self.assertIn("Share with positive IoU: 50.00%", html)
        self.assertIn("Square box (ratio 1)", html)
        self.assertIn("Heatmap of normalized bounding-box centers", html)

    def test_histograms_render_when_measurements_are_almost_equal(self) -> None:
        """Bin nearly identical areas and box shapes without rounding errors."""
        almost_one = nextafter(1.0, 0.0)
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            Image.new("RGB", (8, 8)).save(directory / "objects.png")
            (directory / "objects.txt").write_text(
                f"1 0 0 1 0 1 1 0 1\n2 0 0 {almost_one} 0 {almost_one} 1 0 1\n",
                encoding="utf-8",
            )
            dataset = read_yolo_segmentation(directory)
            report = summarize_annotation_statistics(
                dataset,
                validate_integrity(dataset),
                summarize_image_statistics(dataset.discovery.image_paths),
            )

        self.assertEqual(
            [instance.relative_box_area for instance in report.instances],
            [1.0, almost_one],
        )
        html = render_annotation_statistics_report(report)
        self.assertIn("Instances analyzed: 2", html)

    def test_distinguishes_empty_labels_from_excluded_images(self) -> None:
        """Count invalid, duplicate, or unreadable records without adding zeroes."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            for name in ("background", "partial", "invalid", "missing", "bad", "pair"):
                Image.new("RGB", (8, 8)).save(directory / f"{name}.png")
            (directory / "background.txt").write_text("\n ", encoding="utf-8")
            (directory / "partial.txt").write_text(
                f"{_RECTANGLE}\n{_RECTANGLE}\n9 0 0 2 0 0 1\nmalformed\n",
                encoding="utf-8",
            )
            (directory / "invalid.txt").write_text("1 0 0 0.5 0 1 0", encoding="utf-8")
            (directory / "bad.txt").write_bytes(b"\xff")
            Image.new("RGB", (8, 8)).save(directory / "pair.jpg")
            (directory / "pair.txt").write_text(_RECTANGLE, encoding="utf-8")
            (directory / "corrupt.png").write_bytes(b"corrupt")
            (directory / "corrupt.txt").write_text(_RECTANGLE, encoding="utf-8")

            dataset = read_yolo_segmentation(directory)
            report = summarize_annotation_statistics(
                dataset,
                validate_integrity(dataset, valid_class_ids={1}),
                summarize_image_statistics(dataset.discovery.image_paths),
            )

        self.assertEqual(report.density, {0: 1, 1: 1})
        self.assertEqual(len(report.instances), 1)
        self.assertEqual(report.rejected_rows, 4)
        self.assertEqual(
            report.excluded_images,
            {
                "missing_annotation": 1,
                "unreadable_annotation": 1,
                "unreadable_image": 1,
                "ambiguous_pairing": 2,
                "no_valid_rows": 1,
            },
        )

    def test_notebook_cell_displays_report_for_an_empty_split(self) -> None:
        """Execute the new notebook cell with precomputed results and capture HTML."""
        notebook_path = (
            Path(__file__).resolve().parents[1]
            / "notebooks"
            / "packeat_segmentation_train_discovery.ipynb"
        )
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        cell = next(
            cell
            for cell in notebook["cells"]
            if cell["source"] == ["## Annotation Statistics"]
        )
        code = "".join(notebook["cells"][notebook["cells"].index(cell) + 1]["source"])
        displayed_html: list[str] = []
        with TemporaryDirectory() as temporary_directory:
            dataset = read_yolo_segmentation(Path(temporary_directory))
            exec(
                code,
                {
                    "dataset": dataset,
                    "report": validate_integrity(dataset),
                    "image_statistics": summarize_image_statistics(
                        dataset.discovery.image_paths
                    ),
                    "display": displayed_html.append,
                    "HTML": str,
                },
            )

        (html,) = displayed_html
        self.assertIn("Instances analyzed: 0", html)
        self.assertIn("Share with positive IoU: Undefined", html)
        self.assertIn("No instance centers to plot", html)
