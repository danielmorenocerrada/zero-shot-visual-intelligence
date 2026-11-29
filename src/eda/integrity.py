"""Validate image files and polygon annotations and report individual issues."""

from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from fractions import Fraction
from html import escape
from math import fsum
from pathlib import Path

from PIL import Image

from eda.discovery import ParsedDataset


Point = tuple[float, float]
Polygon = tuple[Point, ...]

# Values near this tolerance use exact arithmetic to resolve rounding error.
GEOMETRY_ROUNDING_TOLERANCE = 1e-14

CHECK_LABELS = {
    "unreadable_image": "Corrupt or unreadable images",
    "missing_annotation": "Images without an annotation file",
    "orphan_annotation": "Annotation files without an image",
    "unknown_class_id": "Unknown class IDs",
    "annotation_format": "Invalid annotation format",
    "out_of_bounds": "Coordinates outside image bounds",
    "invalid_polygon": "Invalid or degenerate polygons",
    "zero_area_box": "Zero-area bounding boxes derived from polygons",
    "duplicate_annotation": "Duplicate annotations",
    "no_objects": "Images with no valid annotated objects",
    "unreadable_annotation": "Unreadable annotation files",
    "ambiguous_pairing": "Ambiguous image and annotation pairing",
}


@dataclass(frozen=True)
class PolygonAnnotation:
    """One annotation and its normalized coordinates in (x, y) order."""

    line_number: int
    class_id: int
    vertices: Polygon


@dataclass(frozen=True)
class IntegrityIssue:
    """One finding, with a one-based source line when available."""

    check: str
    path: Path
    message: str
    line_number: int | None = None
    severity: str = "Error"
    related_check: str | None = None


@dataclass(frozen=True)
class ImageAnnotations:
    """Readable annotation file associated with one image."""

    path: Path
    annotations: tuple[PolygonAnnotation, ...]
    has_records: bool


@dataclass(frozen=True)
class IntegrityDataset:
    """Inventory data and detailed records needed to validate a split."""

    discovery: ParsedDataset
    annotations_by_image: Mapping[Path, ImageAnnotations]
    unpaired_annotations: tuple[ImageAnnotations, ...]
    issues: tuple[IntegrityIssue, ...]


@dataclass(frozen=True)
class IntegrityReport:
    """Integrity findings and whether a class catalogue was supplied."""

    issues: tuple[IntegrityIssue, ...]
    checked_class_ids: bool

    @property
    def counts_by_check(self) -> dict[str, int | None]:
        """Return check counts, using None for an unevaluated class catalogue."""
        counts: Counter[str] = Counter()
        for issue in self.issues:
            counts[issue.check] += 1
            if issue.related_check is not None:
                counts[issue.related_check] += 1
        totals: dict[str, int | None] = {check: counts[check] for check in CHECK_LABELS}
        if not self.checked_class_ids:
            totals["unknown_class_id"] = None
        return totals


def _without_closing_vertex(vertices: Polygon) -> Polygon:
    """Normalize an optional explicit closing vertex."""
    return vertices[:-1] if vertices[0] == vertices[-1] else vertices


def _polygon_key(vertices: Polygon) -> Polygon:
    """Canonicalize a polygon under cyclic shifts and reversed winding."""
    first_point = min(vertices)
    return min(
        ordered[index:] + ordered[:index]
        for ordered in (vertices, vertices[::-1])
        for index, point in enumerate(ordered)
        if point == first_point
    )


def _cross(origin: Point, first: Point, second: Point) -> float:
    """Return the signed cross product of two vectors with a common origin."""
    return (first[0] - origin[0]) * (second[1] - origin[1]) - (
        first[1] - origin[1]
    ) * (second[0] - origin[0])


def _within_segment(first: Point, second: Point, point: Point) -> bool:
    """Check whether a collinear point lies on a closed segment."""
    return (
        min(first[0], second[0]) <= point[0] <= max(first[0], second[0])
        and min(first[1], second[1]) <= point[1] <= max(first[1], second[1])
    )


def _orientation(origin: Point, first: Point, second: Point) -> int:
    """Return the turn sign, falling back to exact arithmetic near cancellation."""
    if origin[0] == first[0] == second[0] or origin[1] == first[1] == second[1]:
        return 0
    positive_term = (first[0] - origin[0]) * (second[1] - origin[1])
    negative_term = (first[1] - origin[1]) * (second[0] - origin[0])
    turn = positive_term - negative_term
    if abs(turn) <= GEOMETRY_ROUNDING_TOLERANCE * (
        abs(positive_term) + abs(negative_term)
    ):
        (x0, y0), (x1, y1), (x2, y2) = (
            (Fraction(str(x)), Fraction(str(y))) for x, y in (origin, first, second)
        )
        exact_turn = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        return (exact_turn > 0) - (exact_turn < 0)
    return (turn > 0) - (turn < 0)


def _intersects(first: Point, second: Point, third: Point, fourth: Point) -> bool:
    """Detect crossings, touches and collinear overlaps between two edges."""
    first_turn = _orientation(first, second, third)
    second_turn = _orientation(first, second, fourth)
    third_turn = _orientation(third, fourth, first)
    fourth_turn = _orientation(third, fourth, second)
    return (
        (first_turn == 0 and _within_segment(first, second, third))
        or (second_turn == 0 and _within_segment(first, second, fourth))
        or (third_turn == 0 and _within_segment(third, fourth, first))
        or (fourth_turn == 0 and _within_segment(third, fourth, second))
        or (first_turn * second_turn < 0 and third_turn * fourth_turn < 0)
    )


def _has_self_intersection(vertices: Polygon) -> bool:
    """Compare nonadjacent edges whose bounding rectangles overlap."""
    edges = []
    for index, first in enumerate(vertices):
        second = vertices[(index + 1) % len(vertices)]
        left, right = sorted((first[0], second[0]))
        bottom, top = sorted((first[1], second[1]))
        edges.append((left, right, bottom, top, index, first, second))
    edges.sort()

    for edge_index, (_, right, bottom, top, index, first, second) in enumerate(edges):
        for candidate_index in range(edge_index + 1, len(edges)):
            left, _, other_bottom, other_top, other_index, third, fourth = edges[
                candidate_index
            ]
            if left > right:
                break
            if abs(index - other_index) in (1, len(vertices) - 1):
                continue
            if other_bottom <= top and bottom <= other_top:
                if _intersects(first, second, third, fourth):
                    return True
    return False


def _polygon_problem(vertices: Polygon) -> str | None:
    """Return the reason an in-bounds polygon is invalid, if any."""
    distinct_vertices = len(set(vertices))
    if distinct_vertices < 3:
        return "Polygon has fewer than three distinct vertices."
    if distinct_vertices < len(vertices):
        return "Polygon repeats a vertex."
    if _has_self_intersection(vertices):
        return "Polygon intersects itself."
    for index, vertex in enumerate(vertices):
        previous = vertices[index - 1]
        following = vertices[(index + 1) % len(vertices)]
        if _orientation(vertex, previous, following) == 0 and (
            _within_segment(vertex, previous, following)
            or _within_segment(vertex, following, previous)
        ):
            return "Consecutive polygon edges overlap."
    terms = [
        _cross(vertices[0], vertices[index], vertices[index + 1])
        for index in range(1, len(vertices) - 1)
    ]
    if abs(fsum(terms)) <= GEOMETRY_ROUNDING_TOLERANCE:
        # Resolve near-zero floating-point areas without a minimum-area rule.
        exact = [(Fraction(str(x)), Fraction(str(y))) for x, y in vertices]
        if not sum(
            x1 * y2 - y1 * x2
            for (x1, y1), (x2, y2) in zip(exact, exact[1:] + exact[:1])
        ):
            return "Polygon has zero area."
    return None


def _check_annotations(
    image_path: Path | None,
    source: ImageAnnotations,
    valid_class_ids: Collection[int] | None,
) -> list[IntegrityIssue]:
    """Validate one image's annotations and distinguish empty from invalid."""
    issues: list[IntegrityIssue] = []
    first_lines: dict[tuple[int, Polygon], int] = {}
    valid_count = 0
    for annotation in source.annotations:
        line_number = annotation.line_number
        class_id = annotation.class_id
        class_known = valid_class_ids is None or class_id in valid_class_ids
        if not class_known:
            issues.append(
                IntegrityIssue(
                    "unknown_class_id",
                    source.path,
                    f"Unknown class ID {class_id}.",
                    line_number,
                )
            )
        vertices = _without_closing_vertex(annotation.vertices)
        vertices_in_bounds = all(
            0 <= coordinate <= 1 for point in vertices for coordinate in point
        )
        if not vertices_in_bounds:
            issues.append(
                IntegrityIssue(
                    "out_of_bounds",
                    source.path,
                    "Normalized polygon coordinates must be in [0, 1].",
                    line_number,
                )
            )

        x_coordinates, y_coordinates = zip(*vertices)
        zero_area_box = (
            min(x_coordinates) == max(x_coordinates)
            or min(y_coordinates) == max(y_coordinates)
        )
        problem = _polygon_problem(vertices) if vertices_in_bounds else None
        if problem or zero_area_box:
            reasons = [problem] if problem else []
            if zero_area_box:
                reasons.append("The derived bounding box has zero width or height.")
            issues.append(
                IntegrityIssue(
                    "invalid_polygon",
                    source.path,
                    " ".join(reasons),
                    line_number,
                    related_check="zero_area_box" if zero_area_box else None,
                )
            )

        key = (class_id, _polygon_key(vertices))
        if key in first_lines:
            issues.append(
                IntegrityIssue(
                    "duplicate_annotation",
                    source.path,
                    f"Duplicates the annotation on line {first_lines[key]}.",
                    line_number,
                )
            )
        else:
            first_lines[key] = line_number
        if class_known and vertices_in_bounds and not (problem or zero_area_box):
            valid_count += 1

    if image_path is not None and valid_count == 0:
        if source.has_records:
            message = f"{source.path.name} contains rows but no valid objects."
        else:
            message = (
                f"{source.path.name} is empty and may represent a background image."
            )
        issues.append(
            IntegrityIssue("no_objects", image_path, message, severity="Warning")
        )
    return issues


def validate_integrity(
    dataset: IntegrityDataset, *, valid_class_ids: Collection[int] | None = None
) -> IntegrityReport:
    """Decode images and validate parsed polygons against dataset rules.

    Parameters
    ----------
    dataset : IntegrityDataset
        Split paths, source locations, normalized polygons, and parser issues.
    valid_class_ids : Collection[int] or None
        Allowed class IDs. If omitted, class membership is not evaluated.

    Returns
    -------
    IntegrityReport
        Findings from the available files and the class membership status.
    """
    issues = list(dataset.issues)
    for image_path in dataset.discovery.image_paths:
        try:
            with Image.open(image_path) as image:
                for frame_index in range(getattr(image, "n_frames", 1)):
                    image.seek(frame_index)
                    image.load()
        except (
            OSError,
            EOFError,
            ValueError,
            SyntaxError,
            Image.DecompressionBombError,
        ) as error:
            issues.append(IntegrityIssue("unreadable_image", image_path, str(error)))
        annotations = dataset.annotations_by_image.get(image_path)
        if annotations is not None:
            issues.extend(_check_annotations(image_path, annotations, valid_class_ids))
    for annotations in dataset.unpaired_annotations:
        issues.extend(_check_annotations(None, annotations, valid_class_ids))
    return IntegrityReport(tuple(issues), valid_class_ids is not None)


def render_integrity_report(report: IntegrityReport, split_directory: Path) -> str:
    """Render check totals and all findings as HTML for notebook display.

    Parameters
    ----------
    report : IntegrityReport
        Findings and check status for the split.
    split_directory : pathlib.Path
        Split path used by the parser, relative to which locations are displayed.

    Returns
    -------
    str
        HTML with the check summary and an expandable table of findings.
    """
    details = []
    for issue in report.issues:
        path = issue.path.relative_to(split_directory).as_posix()
        line = str(issue.line_number) if issue.line_number is not None else ""
        message = issue.message.replace(str(issue.path), path)
        columns = (issue.severity, CHECK_LABELS[issue.check], path, line, message)
        details.append(
            "<tr>" + "".join(f"<td>{escape(text)}</td>" for text in columns) + "</tr>"
        )

    summary_rows = []
    for check, count in report.counts_by_check.items():
        label = CHECK_LABELS[check]
        value = (
            "Not evaluated (no class ID catalogue supplied)"
            if count is None
            else str(count)
        )
        summary_rows.append(f"<tr><td>{escape(label)}</td><td>{value}</td></tr>")

    html = (
        "<h3>Data integrity</h3>"
        "<table><thead><tr><th>Check</th><th>Findings</th></tr></thead>"
        f"<tbody>{''.join(summary_rows)}</tbody></table>"
        "<p>Zero-area boxes are included in the polygon findings. "
        "Polygon topology is checked for in-bounds coordinates. "
        "Empty annotation files may represent background images.</p>"
    )
    if details:
        html += (
            f"<details><summary>All findings ({len(details):,})</summary>"
            "<table><thead><tr><th>Severity</th><th>Check</th><th>File</th>"
            "<th>Line</th><th>Details</th></tr></thead>"
            f"<tbody>{''.join(details)}</tbody></table></details>"
        )
    return html
