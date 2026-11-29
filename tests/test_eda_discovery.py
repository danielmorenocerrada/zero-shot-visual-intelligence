"""Regression tests for dataset summaries and YOLO annotation coverage."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from PIL import Image

from eda.discovery import ParsedDataset, summarize_dataset
from eda.parsers.yolo_segmentation import parse_yolo_segmentation


class DatasetDiscoveryTest(TestCase):
    """Exercise discovery with synthetic files and annotation associations."""

    def test_yolo_split_tracks_coverage_and_valid_instances(self) -> None:
        """Count valid rows and distinguish empty, missing, and orphan files."""
        with TemporaryDirectory() as temporary_directory:
            split_directory = Path(temporary_directory)
            for image_stem in ("annotated", "empty", "missing"):
                Image.new("RGB", (4, 4)).save(split_directory / f"{image_stem}.jpg")
            (split_directory / "annotated.txt").write_text(
                "0 0 0 1 0 0 1\n0 0 0 1 0 0 1\n3 0 0 1 0 0 1\n7 0 0 2 0 0 1\n",
                encoding="utf-8",
            )
            (split_directory / "empty.txt").write_text(" \n", encoding="utf-8")
            (split_directory / "orphan.txt").write_text(
                "9 0 0 1 0 0 1\n", encoding="utf-8"
            )

            summary = summarize_dataset(parse_yolo_segmentation(split_directory))

            self.assertEqual(summary.image_count, 3)
            self.assertEqual(summary.instance_count, 3)
            self.assertEqual(summary.observed_class_ids, (0, 3))
            self.assertEqual(summary.image_formats, {(".jpg", "JPEG"): 3})
            self.assertEqual(summary.annotated_image_count, 2)
            self.assertEqual(summary.unannotated_image_count, 1)
            self.assertEqual(summary.empty_annotation_file_count, 1)
            self.assertEqual(summary.unmatched_annotation_file_count, 1)
            self.assertEqual(summary.invalid_annotation_count, 1)
            self.assertEqual(
                summary.total_bytes,
                sum(path.stat().st_size for path in split_directory.iterdir()),
            )

    def test_discovery_accepts_one_annotation_file_for_multiple_images(self) -> None:
        """Count a shared annotation source once and track associations per image."""
        with TemporaryDirectory() as temporary_directory:
            split_directory = Path(temporary_directory)
            first_image = split_directory / "first.png"
            second_image = split_directory / "second.png"
            for image_path in (first_image, second_image):
                Image.new("RGB", (4, 4)).save(image_path)
            annotation_path = split_directory / "annotations.json"
            annotation_path.write_text("{}", encoding="utf-8")
            dataset = ParsedDataset(
                image_paths=(first_image, second_image),
                annotation_paths=(annotation_path,),
                class_ids_by_image={first_image: (2,), second_image: (2, 5)},
                annotation_format="Synthetic JSON",
                empty_annotation_file_count=0,
                unmatched_annotation_file_count=0,
                invalid_annotation_count=0,
            )

            summary = summarize_dataset(dataset)

            self.assertEqual(summary.annotation_bytes, annotation_path.stat().st_size)
            self.assertEqual(summary.annotation_format, "Synthetic JSON")
            self.assertEqual(summary.annotated_image_count, 2)
            self.assertEqual(summary.instance_count, 3)
            self.assertEqual(summary.observed_class_ids, (2, 5))
