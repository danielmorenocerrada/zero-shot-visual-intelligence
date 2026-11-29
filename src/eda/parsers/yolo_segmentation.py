"""Read flat YOLO Segmentation splits with images and labels side by side."""

from pathlib import Path

from PIL import Image

from eda.discovery import ParsedDataset


ANNOTATION_EXTENSION = ".txt"
MINIMUM_POLYGON_VERTICES = 3


def _parse_polygon_class(annotation_line: str) -> int | None:
    """Return the class for a row with at least three normalized (x, y) pairs."""
    tokens = annotation_line.split()
    coordinate_count = len(tokens) - 1
    if coordinate_count < 2 * MINIMUM_POLYGON_VERTICES or coordinate_count % 2:
        return None

    class_token, *coordinate_tokens = tokens
    try:
        class_id = int(class_token)
        coordinates = [float(token) for token in coordinate_tokens]
    except ValueError:
        return None
    if class_id < 0 or any(not 0 <= coordinate <= 1 for coordinate in coordinates):
        return None
    return class_id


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
    image_extensions = {
        extension
        for extension, image_format in Image.registered_extensions().items()
        if image_format in Image.OPEN
    }
    images_by_stem: dict[str, Path] = {}
    annotations_by_stem: dict[str, Path] = {}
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
        if file_path.stem in paths_by_stem:
            raise ValueError(f"Ambiguous filename stem for {file_path.name}")
        paths_by_stem[file_path.stem] = file_path

    class_ids_by_image: dict[Path, tuple[int, ...]] = {}
    invalid_annotation_count = 0
    empty_annotation_file_count = 0
    for stem in sorted(images_by_stem.keys() & annotations_by_stem.keys()):
        annotation_text = annotations_by_stem[stem].read_text(encoding="utf-8-sig")
        class_ids: list[int] = []
        has_records = False
        for annotation_row in annotation_text.splitlines():
            if not annotation_row.strip():
                continue
            has_records = True
            class_id = _parse_polygon_class(annotation_row)
            if class_id is None:
                invalid_annotation_count += 1
            else:
                class_ids.append(class_id)
        if not has_records:
            empty_annotation_file_count += 1
        class_ids_by_image[images_by_stem[stem]] = tuple(class_ids)

    annotation_format = (
        ".txt, YOLO Segmentation-compatible polygons"
        if any(class_ids_by_image.values())
        else "No valid rows to identify the format"
    )
    unmatched_annotation_file_count = len(annotations_by_stem) - len(class_ids_by_image)
    return ParsedDataset(
        image_paths=tuple(images_by_stem.values()),
        annotation_paths=tuple(annotations_by_stem.values()),
        class_ids_by_image=class_ids_by_image,
        annotation_format=annotation_format,
        empty_annotation_file_count=empty_annotation_file_count,
        unmatched_annotation_file_count=unmatched_annotation_file_count,
        invalid_annotation_count=invalid_annotation_count,
    )
