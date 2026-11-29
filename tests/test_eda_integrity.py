"""Regression tests for complete image decoding and annotation integrity."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from PIL import Image

from eda.discovery import summarize_dataset
from eda.integrity import render_integrity_report, validate_integrity
from eda.parsers.yolo_segmentation import read_yolo_segmentation


class DatasetIntegrityTest(TestCase):
    """Check integrity findings against small synthetic splits."""

    def test_reports_decode_failures_and_unreadable_labels(self) -> None:
        """Read headers successfully while reporting truncated pixels and bad labels."""
        with TemporaryDirectory() as temporary_directory:
            split = Path(temporary_directory)
            truncated_image = split / "truncated.bmp"
            Image.new("RGB", (8, 8)).save(truncated_image)
            truncated_image.write_bytes(truncated_image.read_bytes()[:-20])
            with Image.open(truncated_image) as image:
                self.assertEqual(image.format, "BMP")

            for stem in ("empty", "unreadable", "invalid", "ambiguous"):
                Image.new("RGB", (4, 4)).save(split / f"{stem}.png")
            Image.new("RGB", (4, 4)).save(split / "ambiguous.jpg")
            (split / "empty.txt").write_text(" \n", encoding="utf-8")
            (split / "unreadable.txt").write_bytes(b"\xff")
            (split / "invalid.txt").write_text(
                "\n0 0 0 1 0 nan 1\n-1 0 0 1 0 0 1\n0 0 0 1 0 0\n",
                encoding="utf-8",
            )
            (split / "orphan.txt").write_text("invalid", encoding="utf-8")
            (split / "ambiguous.txt").write_text("0 0 0 1 0 0 1", encoding="utf-8")

            dataset = read_yolo_segmentation(split)
            summary = summarize_dataset(dataset.discovery)
            report = validate_integrity(dataset)

            self.assertEqual(summary.image_count, 6)
            self.assertEqual(summary.empty_annotation_file_count, 1)
            self.assertEqual(summary.invalid_annotation_count, 3)
            self.assertFalse(report.checked_class_ids)
            self.assertIsNone(report.counts_by_check["unknown_class_id"])
            self.assertEqual(
                Counter(issue.check for issue in report.issues),
                {
                    "unreadable_image": 1,
                    "missing_annotation": 1,
                    "orphan_annotation": 1,
                    "unreadable_annotation": 1,
                    "annotation_format": 4,
                    "no_objects": 2,
                    "ambiguous_pairing": 3,
                },
            )
            invalid_lines = [
                issue.line_number
                for issue in report.issues
                if issue.path.name == "invalid.txt"
            ]
            self.assertEqual(invalid_lines, [2, 3, 4])
            html = render_integrity_report(report, split)
            self.assertIn("Not evaluated", html)
            self.assertIn("All findings (13)", html)

    def test_reports_geometry_duplicate_contours_and_catalogue_membership(self) -> None:
        """Report distinct geometry issues and accept a tiny valid triangle."""
        with TemporaryDirectory() as temporary_directory:
            split = Path(temporary_directory)
            Image.new("RGB", (4, 4)).save(split / "geometry.png")
            (split / "geometry.txt").write_text(
                "\n".join(
                    (
                        "0 0 0 1 0 0 1",
                        "0 0 1 1 0 0 0 0 1",
                        "7 0 0 1 0 0 1",
                        "0 0 0 1.1 0 0 1",
                        "0 0 0 0.5 0 1 0",
                        "0 0 0 1 1 0 1 1 0",
                        "0 0 0 0 0 1 1",
                        "0 0 0 0.000000001 0 0 0.000000001",
                        "0 0 0 1e-190 0 0 1e-190",
                    )
                ),
                encoding="utf-8",
            )

            report = validate_integrity(
                read_yolo_segmentation(split), valid_class_ids={0}
            )
            findings = {(issue.check, issue.line_number) for issue in report.issues}
            self.assertTrue(report.checked_class_ids)
            self.assertEqual(report.counts_by_check["zero_area_box"], 1)
            self.assertEqual(
                findings,
                {
                    ("duplicate_annotation", 2),
                    ("unknown_class_id", 3),
                    ("out_of_bounds", 4),
                    ("invalid_polygon", 5),
                    ("invalid_polygon", 6),
                    ("invalid_polygon", 7),
                },
            )
            derived_box_findings = [
                issue.line_number
                for issue in report.issues
                if issue.related_check == "zero_area_box"
            ]
            self.assertEqual(derived_box_findings, [5])
