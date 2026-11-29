"""Summarize image datasets from format-independent records."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


BYTES_PER_GIBIBYTE = 1024**3


@dataclass(frozen=True)
class ParsedDataset:
    """Files, annotation associations, and diagnostics for one split.

    Each file path is listed once. Images with no associated annotation
    are absent from `class_ids_by_image`. An empty tuple denotes an
    associated image with no valid instances. The file and record
    diagnostics for empty and invalid annotations count associated
    annotations only.
    """

    image_paths: tuple[Path, ...]
    annotation_paths: tuple[Path, ...]
    class_ids_by_image: Mapping[Path, tuple[int, ...]]
    annotation_format: str
    empty_annotation_file_count: int
    unmatched_annotation_file_count: int
    invalid_annotation_count: int


@dataclass(frozen=True)
class DatasetSummary:
    """Inventory counts, logical sizes in bytes, and annotation coverage.

    Image format counts are keyed by (lowercase extension, header format).
    Observed class IDs are sorted and come from valid instances.
    """

    image_count: int
    instance_count: int
    observed_class_ids: tuple[int, ...]
    image_bytes: int
    annotation_bytes: int
    image_formats: Mapping[tuple[str, str], int]
    annotation_format: str
    annotated_image_count: int
    empty_annotation_file_count: int
    unmatched_annotation_file_count: int
    invalid_annotation_count: int

    @property
    def class_count(self) -> int:
        """Return the number of observed classes."""
        return len(self.observed_class_ids)

    @property
    def total_bytes(self) -> int:
        """Return the combined logical size of images and annotations."""
        return self.image_bytes + self.annotation_bytes

    @property
    def total_gibibytes(self) -> float:
        """Return the combined logical size in GiB."""
        return self.total_bytes / BYTES_PER_GIBIBYTE

    @property
    def unannotated_image_count(self) -> int:
        """Return the number of images with no associated annotation."""
        return self.image_count - self.annotated_image_count


def summarize_dataset(dataset: ParsedDataset) -> DatasetSummary:
    """Summarize files and valid instances in a parsed split.

    Parameters
    ----------
    dataset : ParsedDataset
        Files and associations supplied by a dataset parser.

    Returns
    -------
    DatasetSummary
        Counts, logical file sizes, image header formats, and coverage.

    Raises
    ------
    OSError
        If file size metadata cannot be read.
    """
    image_formats: Counter[tuple[str, str]] = Counter()
    for image_path in dataset.image_paths:
        try:
            with Image.open(image_path) as image:
                image_format = image.format or "Unidentified"
        except (OSError, Image.DecompressionBombError):
            image_format = "Unreadable header"
        image_formats[image_path.suffix.lower(), image_format] += 1

    instance_count = 0
    observed_class_ids: set[int] = set()
    for image_class_ids in dataset.class_ids_by_image.values():
        instance_count += len(image_class_ids)
        observed_class_ids.update(image_class_ids)

    return DatasetSummary(
        image_count=len(dataset.image_paths),
        instance_count=instance_count,
        observed_class_ids=tuple(sorted(observed_class_ids)),
        image_bytes=sum(path.stat().st_size for path in dataset.image_paths),
        annotation_bytes=sum(path.stat().st_size for path in dataset.annotation_paths),
        image_formats=dict(sorted(image_formats.items())),
        annotation_format=dataset.annotation_format,
        annotated_image_count=len(dataset.class_ids_by_image),
        empty_annotation_file_count=dataset.empty_annotation_file_count,
        unmatched_annotation_file_count=dataset.unmatched_annotation_file_count,
        invalid_annotation_count=dataset.invalid_annotation_count,
    )
