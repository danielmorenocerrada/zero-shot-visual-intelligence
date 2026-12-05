"""Measure instance geometry and spatial distribution from parsed annotations."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape
from itertools import combinations
from math import comb, fsum, hypot
from pathlib import Path

import numpy as np

from eda.image_statistics import ImageStatisticsReport
from eda.integrity import IntegrityDataset, IntegrityReport, Polygon


HEATMAP_SIZE = 20
HISTOGRAM_BIN_COUNT = 16
IOU_BIN_COUNT = 10
REJECTED_ROW_CHECKS = {
    "annotation_format",
    "out_of_bounds",
    "invalid_polygon",
    "zero_area_box",
    "unknown_class_id",
    "duplicate_annotation",
}
EXCLUSION_LABELS = {
    "unreadable_image": "Unreadable images",
    "missing_annotation": "Missing labels",
    "unreadable_annotation": "Unreadable labels",
    "ambiguous_pairing": "Ambiguous pairings",
    "no_valid_rows": "Labels with all rows rejected",
}

BoundingBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class InstanceMeasurements:
    """Measure a polygon and its axis-aligned bounding box.

    Relative areas use the full image area as denominator. Aspect ratio is
    width over height in pixels. Mask area and perimeter use square pixels
    and pixels, respectively. Mask fill is relative to the bounding box.
    """

    relative_box_area: float
    box_aspect_ratio: float
    mask_area_px2: float
    relative_mask_area: float
    mask_perimeter_px: float
    vertex_count: int
    mask_box_fill: float


@dataclass(frozen=True)
class AnnotationStatisticsReport:
    """Instance measurements and per-image aggregates for one split.

    Density keys are valid instance counts, including zero for empty labels.
    Heatmap rows increase downward and columns increase to the right. Positive
    IoUs are counted in equal-width bins across [0, 1], with 1 in the last bin.
    Exclusion counts assign each omitted image to its first blocking reason.
    Rejected rows are counted once across readable, unambiguously paired labels.
    """

    instances: tuple[InstanceMeasurements, ...]
    density: Mapping[int, int]
    excluded_images: Mapping[str, int]
    rejected_rows: int
    total_box_pairs: int
    positive_iou_counts: tuple[int, ...]
    center_heatmap: tuple[tuple[int, ...], ...]

    @property
    def overlapping_pair_fraction(self) -> float | None:
        """Return the share of pairs with positive IoU, if any were evaluated."""
        if self.total_box_pairs == 0:
            return None
        return sum(self.positive_iou_counts) / self.total_box_pairs


def _measure_polygon(
    vertices: Polygon, width: int, height: int
) -> tuple[BoundingBox, InstanceMeasurements]:
    """Measure a valid normalized polygon in the stored image coordinate frame."""
    if vertices[0] == vertices[-1]:
        vertices = vertices[:-1]
    x_coordinates, y_coordinates = zip(*vertices, strict=True)
    left, top = min(x_coordinates), min(y_coordinates)
    right, bottom = max(x_coordinates), max(y_coordinates)
    box_width, box_height = right - left, bottom - top
    box_area = box_width * box_height

    # Translate to the box origin to reduce cancellation for small polygons.
    local_vertices = tuple((x - left, y - top) for x, y in vertices)
    edges = tuple(zip(local_vertices, local_vertices[1:] + local_vertices[:1]))
    mask_area = abs(fsum(x1 * y2 - y1 * x2 for (x1, y1), (x2, y2) in edges)) / 2
    if box_area == 0:
        # A positive area can underflow when both sides are extremely small.
        local_mask_fill = abs(
            fsum(
                (x1 / box_width) * (y2 / box_height)
                - (y1 / box_height) * (x2 / box_width)
                for (x1, y1), (x2, y2) in edges
            )
        ) / 2
    else:
        local_mask_fill = mask_area / box_area
    perimeter = fsum(
        hypot((x2 - x1) * width, (y2 - y1) * height) for (x1, y1), (x2, y2) in edges
    )
    return (left, top, right, bottom), InstanceMeasurements(
        relative_box_area=box_area,
        box_aspect_ratio=(box_width * width) / (box_height * height),
        mask_area_px2=mask_area * width * height,
        relative_mask_area=mask_area,
        mask_perimeter_px=perimeter,
        vertex_count=len(vertices),
        mask_box_fill=min(1.0, local_mask_fill),
    )


def _box_iou(first_box: BoundingBox, second_box: BoundingBox) -> float:
    """Return IoU from normalized bounds, where the image scale cancels."""
    first_left, first_top, first_right, first_bottom = first_box
    second_left, second_top, second_right, second_bottom = second_box
    intersection_width = min(first_right, second_right) - max(first_left, second_left)
    intersection_height = min(first_bottom, second_bottom) - max(first_top, second_top)
    if intersection_width <= 0 or intersection_height <= 0:
        return 0.0
    intersection_area = intersection_width * intersection_height
    first_width, first_height = first_right - first_left, first_bottom - first_top
    second_width, second_height = second_right - second_left, second_bottom - second_top
    union_area = (
        first_width * first_height + second_width * second_height - intersection_area
    )
    if union_area == 0:
        width_scale = max(first_width, second_width)
        height_scale = max(first_height, second_height)
        intersection_area = (intersection_width / width_scale) * (
            intersection_height / height_scale
        )
        union_area = (
            (first_width / width_scale) * (first_height / height_scale)
            + (second_width / width_scale) * (second_height / height_scale)
            - intersection_area
        )
    return intersection_area / union_area


def summarize_annotation_statistics(
    dataset: IntegrityDataset,
    integrity_report: IntegrityReport,
    image_statistics: ImageStatisticsReport,
) -> AnnotationStatisticsReport:
    """Measure the valid annotations of one previously inspected split.

    Parameters
    ----------
    dataset : IntegrityDataset
        Parsed annotations with source locations and label associations.
    integrity_report : IntegrityReport
        Findings for this dataset, including class membership if evaluated.
    image_statistics : ImageStatisticsReport
        Measurements for the same split, with stored image sizes in pixels.

    Returns
    -------
    AnnotationStatisticsReport
        Instance measurements, density, pairwise box IoU counts and a heatmap.
        Images without measurable dimensions are excluded before label checks.
    """
    dimensions = {
        image.path: (image.width, image.height) for image in image_statistics.images
    }
    unreadable_images: set[Path] = set()
    ambiguous_paths: set[Path] = set()
    rejected_lines: defaultdict[Path, set[int]] = defaultdict(set)
    for issue in integrity_report.issues:
        if issue.check == "unreadable_image":
            unreadable_images.add(issue.path)
        elif issue.check == "ambiguous_pairing":
            ambiguous_paths.add(issue.path)
        elif issue.line_number is not None and issue.check in REJECTED_ROW_CHECKS:
            rejected_lines[issue.path].add(issue.line_number)

    instances: list[InstanceMeasurements] = []
    density: Counter[int] = Counter()
    excluded_images: Counter[str] = Counter()
    heatmap = [[0] * HEATMAP_SIZE for _ in range(HEATMAP_SIZE)]
    positive_iou_counts = [0] * IOU_BIN_COUNT
    total_box_pairs = 0

    for image_path in dataset.discovery.image_paths:
        if image_path in unreadable_images or image_path not in dimensions:
            excluded_images["unreadable_image"] += 1
            continue
        if image_path in ambiguous_paths:
            excluded_images["ambiguous_pairing"] += 1
            continue
        source = dataset.annotations_by_image.get(image_path)
        if source is None:
            reason = (
                "unreadable_annotation"
                if image_path in dataset.discovery.class_ids_by_image
                else "missing_annotation"
            )
            excluded_images[reason] += 1
            continue

        width, height = dimensions[image_path]
        boxes: list[BoundingBox] = []
        for annotation in source.annotations:
            if annotation.line_number in rejected_lines.get(source.path, ()):
                continue
            box, measurements = _measure_polygon(annotation.vertices, width, height)
            boxes.append(box)
            instances.append(measurements)
            left, top, right, bottom = box
            column = min(int((left + right) / 2 * HEATMAP_SIZE), HEATMAP_SIZE - 1)
            row = min(int((top + bottom) / 2 * HEATMAP_SIZE), HEATMAP_SIZE - 1)
            heatmap[row][column] += 1

        if source.has_records and not boxes:
            excluded_images["no_valid_rows"] += 1
            continue
        density[len(boxes)] += 1
        total_box_pairs += comb(len(boxes), 2)
        for first_box, second_box in combinations(boxes, 2):
            iou = _box_iou(first_box, second_box)
            if iou > 0:
                bin_index = min(int(iou * IOU_BIN_COUNT), IOU_BIN_COUNT - 1)
                positive_iou_counts[bin_index] += 1

    paired_label_paths = {
        source.path for source in dataset.annotations_by_image.values()
    }
    return AnnotationStatisticsReport(
        instances=tuple(instances),
        density=dict(sorted(density.items())),
        excluded_images=dict(excluded_images),
        rejected_rows=sum(
            len(rejected_lines.get(path, ())) for path in paired_label_paths
        ),
        total_box_pairs=total_box_pairs,
        positive_iou_counts=tuple(positive_iou_counts),
        center_heatmap=tuple(tuple(row) for row in heatmap),
    )


def _render_bars(
    title: str,
    unit: str,
    bins: Sequence[tuple[str, int]],
    reference_position: float | None = None,
) -> str:
    """Render bars with hover labels and an accessible table of exact counts."""
    heading = f"<h4>{escape(title)}</h4>"
    peak = max((count for _, count in bins), default=0)
    if peak == 0:
        return heading + f"<p>No {escape(unit.lower())} to plot.</p>"
    bars = "".join(
        f'<span title="{escape(label)}: {count}" '
        f'style="flex:1;height:{count / peak:.2%};background:#2e62b1;'
        'outline:1px solid Canvas"></span>'
        for label, count in bins
    )
    rows = "".join(
        f"<tr><td>{escape(label)}</td><td>{count}</td></tr>" for label, count in bins
    )
    reference = ""
    if reference_position is not None:
        reference = (
            '<span title="Square box (ratio 1)" style="position:absolute;'
            f'left:{reference_position:.2%};height:100%;'
            'border-left:2px dashed currentColor"></span>'
        )
    return (
        f"{heading}<p>{escape(unit)} per bin. Vertical scale from 0 to {peak}.</p>"
        '<div style="position:relative;display:flex;align-items:flex-end;'
        'height:4rem;max-width:48rem;border-bottom:1px solid currentColor">'
        f"{bars}{reference}</div>"
        '<div style="display:flex;justify-content:space-between;max-width:48rem">'
        f"<span>{escape(bins[0][0])}</span><span>{escape(bins[-1][0])}</span></div>"
        "<details><summary>Bin counts</summary><table><thead>"
        f'<tr><th scope="col">Bin</th><th scope="col">{escape(unit)}</th></tr>'
        f"</thead><tbody>{rows}</tbody></table></details>"
    )


def _render_distribution(
    title: str,
    readings: Sequence[float],
    *,
    logarithmic: bool = False,
    square_reference: bool = False,
) -> str:
    """Bin instance measurements and map log-scale labels to original units."""
    if not readings:
        return _render_bars(title, "Instances", ())
    plotted = np.asarray(readings)
    plottable = np.isfinite(plotted)
    if logarithmic:
        plottable &= plotted > 0
    plotted = plotted[plottable]
    omitted_count = len(readings) - len(plotted)
    note = (
        f"<p>Instances outside the plottable range: {omitted_count}</p>"
        if omitted_count
        else ""
    )
    if plotted.size == 0:
        return _render_bars(title, "Instances", ()) + note
    if logarithmic:
        plotted = np.log10(plotted)
    lower, upper = float(plotted.min()), float(plotted.max())
    if square_reference:
        lower, upper = min(lower, 0), max(upper, 0)
    if lower == upper:
        reference = 0.5 if square_reference else None
        label = 10.0**lower if logarithmic else lower
        bins = [(f"{label:.4g}", len(plotted))]
        return _render_bars(title, "Instances", bins, reference) + note
    # Explicit edges also work when the range is only a few floats wide.
    edges = np.unique(np.linspace(lower, upper, HISTOGRAM_BIN_COUNT + 1))
    counts, edges = np.histogram(plotted, bins=edges)
    if logarithmic:
        edges = np.power(10.0, edges)
    bins = [
        (f"{start:.4g}–{end:.4g}", int(count))
        for start, end, count in zip(edges[:-1], edges[1:], counts, strict=True)
    ]
    reference = -lower / (upper - lower) if square_reference else None
    return _render_bars(title, "Instances", bins, reference) + note


def _render_heatmap(heatmap: tuple[tuple[int, ...], ...]) -> str:
    """Render the normalized center grid with row and column coordinates."""
    heading = "<h4>Spatial distribution</h4>"
    peak = max(map(max, heatmap))
    if peak == 0:
        return heading + "<p>No instance centers to plot.</p>"
    cells = "".join(
        f'<span title="Row {row}, column {column}: {count}" '
        f'style="background:rgba(46,98,177,{count / peak:.4f})"></span>'
        for row, counts in enumerate(heatmap, start=1)
        for column, count in enumerate(counts, start=1)
    )
    return (
        f"{heading}<p>Bounding-box centers on a {HEATMAP_SIZE} × {HEATMAP_SIZE} "
        f"grid. Color scale from 0 to {peak} instances per cell.</p>"
        '<div role="img" aria-label="Heatmap of normalized bounding-box centers" '
        'style="display:grid;width:min(100%,24rem);aspect-ratio:1;'
        f'grid-template-columns:repeat({HEATMAP_SIZE},1fr);'
        'border:1px solid currentColor">'
        f"{cells}</div><p>x increases rightward. y increases downward.</p>"
    )


def render_annotation_statistics_report(report: AnnotationStatisticsReport) -> str:
    """Render coverage, annotation distributions, and spatial counts as HTML.

    Parameters
    ----------
    report : AnnotationStatisticsReport
        Measurements, exclusions, and aggregates for the inspected split.

    Returns
    -------
    str
        A self-contained notebook report with no external assets.
    """
    analyzed_images = sum(report.density.values())
    overlapping_fraction = report.overlapping_pair_fraction
    formatted_fraction = (
        "Undefined" if overlapping_fraction is None else f"{overlapping_fraction:.2%}"
    )
    exclusions = "".join(
        f"<li>{label}: {report.excluded_images.get(reason, 0)}</li>"
        for reason, label in EXCLUSION_LABELS.items()
    )
    overlap_bins = [
        (f"{index / IOU_BIN_COUNT:g}–{(index + 1) / IOU_BIN_COUNT:g}", count)
        for index, count in enumerate(report.positive_iou_counts)
    ]
    instances = report.instances
    return "\n".join(
        (
            f"<p>Images analyzed: {analyzed_images}<br>"
            f"Instances analyzed: {len(instances)}<br>"
            f"Images excluded: {sum(report.excluded_images.values())}<br>"
            f"Rejected annotation rows in paired labels: {report.rejected_rows}</p>",
            f"<details><summary>Excluded images by reason</summary><ul>{exclusions}"
            "</ul></details>",
            _render_distribution(
                "Object size (box fraction of image, log scale)",
                [instance.relative_box_area for instance in instances],
                logarithmic=True,
            ),
            _render_distribution(
                "Object aspect ratio (pixel width / height, log scale)",
                [instance.box_aspect_ratio for instance in instances],
                logarithmic=True,
                square_reference=True,
            ),
            _render_bars(
                "Instance density (objects per image)",
                "Images",
                [
                    (str(count), frequency)
                    for count, frequency in report.density.items()
                ],
            ),
            "<h4>Object overlap</h4>"
            f"<p>Box pairs evaluated: {report.total_box_pairs}<br>"
            f"Share with positive IoU: {formatted_fraction}</p>",
            _render_bars("Positive box IoU", "Pairs", overlap_bins),
            _render_heatmap(report.center_heatmap),
            "<h4>Segmentation</h4>",
            _render_distribution(
                "Mask area (px²)", [instance.mask_area_px2 for instance in instances]
            ),
            _render_distribution(
                "Mask area (fraction of image)",
                [instance.relative_mask_area for instance in instances],
            ),
            _render_distribution(
                "Mask perimeter (px)",
                [instance.mask_perimeter_px for instance in instances],
            ),
            _render_bars(
                "Mask vertex count",
                "Instances",
                [
                    (str(count), frequency)
                    for count, frequency in sorted(
                        Counter(instance.vertex_count for instance in instances).items()
                    )
                ],
            ),
            _render_distribution(
                "Box fraction occupied by mask",
                [instance.mask_box_fill for instance in instances],
            ),
        )
    )
