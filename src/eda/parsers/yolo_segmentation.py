"""Read flat YOLO Segmentation splits with images and labels side by side."""

from collections import defaultdict
from math import isfinite
from pathlib import Path

from PIL import Image

from eda.discovery import ParsedDataset
from eda.integrity import (
    ImageAnnotations,
    IntegrityDataset,
    IntegrityIssue,
    PolygonAnnotation,
)


ANNOTATION_EXTENSION = ".txt"
MINIMUM_POLYGON_VERTICES = 3


def _parse_polygon(annotation_line: str, line_number: int) -> PolygonAnnotation | str:
    """Read one YOLO row while retaining finite out-of-bounds coordinates."""
    tokens = annotation_line.split()
    coordinate_count = len(tokens) - 1
    if coordinate_count < 2 * MINIMUM_POLYGON_VERTICES or coordinate_count % 2:
        return "Expected a class ID and at least three complete (x, y) pairs."

    class_token, *coordinate_tokens = tokens
    try:
        class_id = int(class_token)
    except ValueError:
        return "The class ID must be a non-negative integer."
    if class_id < 0:
        return "The class ID must be a non-negative integer."
    try:
        coordinates = [float(token) for token in coordinate_tokens]
    except ValueError:
        return "Polygon coordinates must be numeric."
    if not all(map(isfinite, coordinates)):
        return "Polygon coordinates must be finite."
    vertices = tuple(zip(coordinates[::2], coordinates[1::2]))
    return PolygonAnnotation(line_number, class_id, vertices)


def parse_yolo_segmentation(split_directory: Path) -> ParsedDataset:
    """Read a flat YOLO Segmentation split with exact filename stem matching.

    Parameters
    ----------
    split_directory : pathlib.Path
        Directory containing images and UTF-8 annotation files with a .txt
        extension.

    Returns
    -------
    ParsedDataset
        Paths, valid instance class IDs by image, and annotation diagnostics.
        Blank lines are ignored. Unpaired annotation files contribute to
        size and coverage only.

    Raises
    ------
    ValueError
        If files of the same kind have an ambiguous name stem.
    OSError
        If the split directory or an associated annotation cannot be read.
    UnicodeDecodeError
        If an associated annotation file is not UTF-8.
    """
    return _read_split(split_directory, collect_issues=False).discovery


def read_yolo_segmentation(split_directory: Path) -> IntegrityDataset:
    """Read a flat YOLO split and collect issues without stopping at bad files.

    Parameters
    ----------
    split_directory : pathlib.Path
        Directory containing image and annotation files.

    Returns
    -------
    IntegrityDataset
        Inventory data, source locations, polygon coordinates, and read issues.

    Raises
    ------
    OSError
        If the split directory itself cannot be scanned.
    """
    return _read_split(split_directory, collect_issues=True)


def _read_split(split_directory: Path, *, collect_issues: bool) -> IntegrityDataset:
    """Read and pair the split once for both inventory and integrity checks."""
    image_extensions = {
        extension
        for extension, image_format in Image.registered_extensions().items()
        if image_format in Image.OPEN
    }
    images_by_stem: defaultdict[str, list[Path]] = defaultdict(list)
    annotations_by_stem: defaultdict[str, list[Path]] = defaultdict(list)
    for file_path in sorted(split_directory.iterdir()):
        if not file_path.is_file():
            continue
        extension = file_path.suffix.lower()
        if extension == ANNOTATION_EXTENSION:
            paths_by_stem = annotations_by_stem
        elif extension in image_extensions:
            paths_by_stem = images_by_stem
        else:
            continue
        if not collect_issues and file_path.stem in paths_by_stem:
            raise ValueError(f"Ambiguous filename stem for {file_path.name}")
        paths_by_stem[file_path.stem].append(file_path)

    class_ids_by_image: dict[Path, tuple[int, ...]] = {}
    annotations_by_image: dict[Path, ImageAnnotations] = {}
    unpaired_annotations: list[ImageAnnotations] = []
    issues: list[IntegrityIssue] = []
    invalid_annotation_count = 0
    empty_annotation_file_count = 0
    unmatched_annotation_file_count = 0
    for stem in sorted(images_by_stem.keys() | annotations_by_stem.keys()):
        image_paths = images_by_stem.get(stem, [])
        annotation_paths = annotations_by_stem.get(stem, [])
        if len(image_paths) > 1 or len(annotation_paths) > 1:
            issues.extend(
                IntegrityIssue(
                    "ambiguous_pairing",
                    path,
                    "Multiple files share this filename stem.",
                )
                for path in (*image_paths, *annotation_paths)
            )
        if not annotation_paths:
            if collect_issues:
                issues.extend(
                    IntegrityIssue("missing_annotation", path, "No matching .txt file.")
                    for path in image_paths
                )
            continue
        if not image_paths:
            unmatched_annotation_file_count += len(annotation_paths)
            if not collect_issues:
                continue
            issues.extend(
                IntegrityIssue("orphan_annotation", path, "No matching image.")
                for path in annotation_paths
            )
        is_paired = len(image_paths) == len(annotation_paths) == 1
        for annotation_path in annotation_paths:
            try:
                source, row_issues, class_ids, invalid_count = _read_annotation(
                    annotation_path, collect_issues=collect_issues
                )
            except (OSError, UnicodeDecodeError) as error:
                if not collect_issues:
                    raise
                issues.append(
                    IntegrityIssue("unreadable_annotation", annotation_path, str(error))
                )
                if is_paired:
                    class_ids_by_image[image_paths[0]] = ()
                continue
            issues.extend(row_issues)
            if is_paired:
                image_path = image_paths[0]
                class_ids_by_image[image_path] = class_ids
                annotations_by_image[image_path] = source
                invalid_annotation_count += invalid_count
                if not source.has_records:
                    empty_annotation_file_count += 1
            elif collect_issues:
                unpaired_annotations.append(source)

    annotation_format = (
        ".txt, YOLO Segmentation-compatible polygons"
        if any(class_ids_by_image.values())
        else "No valid rows to identify the format"
    )
    discovery = ParsedDataset(
        image_paths=tuple(path for paths in images_by_stem.values() for path in paths),
        annotation_paths=tuple(
            path for paths in annotations_by_stem.values() for path in paths
        ),
        class_ids_by_image=class_ids_by_image,
        annotation_format=annotation_format,
        empty_annotation_file_count=empty_annotation_file_count,
        unmatched_annotation_file_count=unmatched_annotation_file_count,
        invalid_annotation_count=invalid_annotation_count,
    )
    return IntegrityDataset(
        discovery, annotations_by_image, tuple(unpaired_annotations), tuple(issues)
    )


def _read_annotation(
    annotation_path: Path, *, collect_issues: bool
) -> tuple[ImageAnnotations, list[IntegrityIssue], tuple[int, ...], int]:
    """Return a file's parsed rows, syntax findings, and discovery counts."""
    annotation_text = annotation_path.read_text(encoding="utf-8-sig")
    annotations: list[PolygonAnnotation] = []
    issues: list[IntegrityIssue] = []
    invalid_count = 0
    has_records = False
    class_ids: list[int] = []
    for line_number, row in enumerate(annotation_text.splitlines(), start=1):
        if not row.strip():
            continue
        has_records = True
        polygon = _parse_polygon(row, line_number)
        if isinstance(polygon, str):
            invalid_count += 1
            if collect_issues:
                issues.append(
                    IntegrityIssue(
                        "annotation_format", annotation_path, polygon, line_number
                    )
                )
            continue
        if collect_issues:
            annotations.append(polygon)
        if all(
            0 <= coordinate <= 1 for point in polygon.vertices for coordinate in point
        ):
            class_ids.append(polygon.class_id)
        else:
            invalid_count += 1
    return (
        ImageAnnotations(annotation_path, tuple(annotations), has_records),
        issues,
        tuple(class_ids),
        invalid_count,
    )
