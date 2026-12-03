"""Check class distribution against synthetic discovery records and YOLO labels."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from PIL import Image

from eda.class_distribution import (
    render_class_distribution_report,
    summarize_class_distribution,
)
from eda.discovery import ParsedDataset, summarize_dataset
from eda.integrity import validate_integrity
from eda.parsers.yolo_segmentation import read_yolo_segmentation


class ClassDistributionTest(TestCase):
    """Verify distinct image counts and repeated annotation counts."""

    def test_counts_classes_instances_and_cooccurrence(self) -> None:
        """Count each class pair once per image and retain zero-class images."""
        image_paths = tuple(Path(f"image_{index}.png") for index in range(6))
        dataset = ParsedDataset(
            image_paths=image_paths,
            annotation_paths=tuple(
                path.with_suffix(".txt") for path in image_paths[:5]
            ),
            class_ids_by_image=dict(
                zip(image_paths[:5], ((7, 2, 7, 2, 7, 7, 7), (2, 7), (2, 11), (2,), ()))
            ),
            annotation_format="Synthetic",
            empty_annotation_file_count=1,
            unmatched_annotation_file_count=0,
            invalid_annotation_count=0,
        )

        report = summarize_class_distribution(dataset)

        self.assertEqual(report.annotated_image_count, 5)
        self.assertEqual(report.unannotated_image_count, 1)
        self.assertEqual(tuple(report.images_per_class), (2, 7, 11))
        self.assertEqual(report.images_per_class, {2: 4, 7: 2, 11: 1})
        self.assertEqual(report.image_percentages_per_class, {2: 80, 7: 40, 11: 20})
        self.assertEqual(report.instances_per_class, {2: 5, 7: 6, 11: 1})
        self.assertEqual(report.classes_per_image_histogram, {0: 1, 1: 1, 2: 3})
        self.assertEqual(report.cooccurrence_counts, {(2, 7): 2, (2, 11): 1})
        self.assertEqual(report.images_with_classes(7, 2), 2)
        self.assertEqual(report.images_with_classes(7, 11), 0)
        self.assertEqual(report.images_with_classes(2, 2), 4)
        self.assertEqual(report.image_imbalance_ratio, 4.0)
        self.assertEqual(report.instance_imbalance_ratio, 6.0)
        html = render_class_distribution_report(report)
        self.assertIn("<tr><td>7</td><td>2</td><td>2</td><td>0</td></tr>", html)
        self.assertIn("<tr><td>2</td><td>4</td><td>80.00%</td><td>5</td></tr>", html)
        self.assertIn(
            "Image imbalance ratio: 4.00 · Max 4 (class IDs 2) · Min 1 (class IDs 11)",
            html,
        )
        self.assertIn(
            "Instance imbalance ratio: 6.00 · "
            "Max 6 (class IDs 7) · Min 1 (class IDs 11)",
            html,
        )

    def test_imbalance_ratios_display_all_tied_class_ids(self) -> None:
        """List every class ID when multiple classes share an extreme."""
        image_path = Path("objects.png")
        dataset = ParsedDataset(
            image_paths=(image_path,),
            annotation_paths=(image_path.with_suffix(".txt"),),
            class_ids_by_image={image_path: (7, 7, 5, 5, 11)},
            annotation_format="Synthetic",
            empty_annotation_file_count=0,
            unmatched_annotation_file_count=0,
            invalid_annotation_count=0,
        )

        html = render_class_distribution_report(summarize_class_distribution(dataset))

        self.assertIn("Max 1 (class IDs 5, 7, 11) · Min 1 (class IDs 5, 7, 11)", html)
        self.assertIn("Max 2 (class IDs 5, 7) · Min 1 (class IDs 11)", html)

    def test_empty_directory_and_empty_annotation_have_undefined_ratios(self) -> None:
        """Distinguish a directory without images from one with a zero-class image."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            empty_report = summarize_class_distribution(
                read_yolo_segmentation(directory).discovery
            )
            Image.new("RGB", (4, 4)).save(directory / "background.png")
            (directory / "background.txt").write_text("\n", encoding="utf-8")
            background_report = summarize_class_distribution(
                read_yolo_segmentation(directory).discovery
            )

        self.assertEqual(empty_report.classes_per_image_histogram, {})
        self.assertEqual(background_report.classes_per_image_histogram, {0: 1})
        for report in (empty_report, background_report):
            self.assertIsNone(report.image_imbalance_ratio)
            self.assertIsNone(report.instance_imbalance_ratio)
            self.assertEqual(report.image_percentages_per_class, {})
            html = render_class_distribution_report(report)
            self.assertIn("Image imbalance ratio: Undefined<br>", html)
            self.assertIn("Instance imbalance ratio: Undefined</p>", html)

    def test_distribution_uses_discovery_counts_before_integrity_findings(self) -> None:
        """Retain accepted duplicates even when integrity reports them."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            Image.new("RGB", (4, 4)).save(directory / "objects.png")
            (directory / "objects.txt").write_text(
                "7 0 0 1 0 0 1\n7 0 0 1 0 0 1\n8 0 0 2 0 0 1\n",
                encoding="utf-8",
            )
            dataset = read_yolo_segmentation(directory)
            discovery_summary = summarize_dataset(dataset.discovery)
            distribution = summarize_class_distribution(dataset.discovery)
            integrity = validate_integrity(dataset)

            self.assertEqual(integrity.counts_by_check["duplicate_annotation"], 1)
            self.assertEqual(integrity.counts_by_check["out_of_bounds"], 1)
            self.assertEqual(distribution.instances_per_class, {7: 2})
            self.assertEqual(
                sum(distribution.instances_per_class.values()),
                discovery_summary.instance_count,
            )
            self.assertEqual(distribution.image_imbalance_ratio, 1.0)
            self.assertEqual(distribution.instance_imbalance_ratio, 1.0)
            self.assertEqual(
                distribution, summarize_class_distribution(dataset.discovery)
            )
