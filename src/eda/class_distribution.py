"""Summarize class representation and co-occurrence in parsed annotations."""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from html import escape
from itertools import combinations

from eda.discovery import ParsedDataset


@dataclass(frozen=True)
class ClassDistributionReport:
    """Class distribution for one parsed dataset.

    Class mappings use observed integer IDs in ascending order. The histogram
    counts images with an annotation association, including a zero-class bin
    when no instances were accepted for some associated images. Pair counts
    are keyed by ascending pairs of distinct IDs. Missing pairs have count zero.
    Imbalance ratios are undefined when there are no observed classes.
    """

    annotated_image_count: int
    unannotated_image_count: int
    images_per_class: Mapping[int, int]
    instances_per_class: Mapping[int, int]
    classes_per_image_histogram: Mapping[int, int]
    cooccurrence_counts: Mapping[tuple[int, int], int]
    image_imbalance_ratio: float | None
    instance_imbalance_ratio: float | None

    @property
    def image_percentages_per_class(self) -> dict[int, float]:
        """Return the percentage of associated images containing each class."""
        return {
            class_id: 100 * image_count / self.annotated_image_count
            for class_id, image_count in self.images_per_class.items()
        }

    def images_with_classes(self, first_class_id: int, second_class_id: int) -> int:
        """Count images containing both IDs, or one class when the IDs match."""
        if first_class_id == second_class_id:
            return self.images_per_class.get(first_class_id, 0)
        class_pair = (
            min(first_class_id, second_class_id),
            max(first_class_id, second_class_id),
        )
        return self.cooccurrence_counts.get(class_pair, 0)


def _imbalance_ratio(counts: Mapping[int, int]) -> float | None:
    """Divide the largest observed class count by the smallest."""
    if not counts:
        return None
    return max(counts.values()) / min(counts.values())


def summarize_class_distribution(dataset: ParsedDataset) -> ClassDistributionReport:
    """Count classes and their co-occurrence from the discovery inventory.

    Parameters
    ----------
    dataset : ParsedDataset
        Inventory for one directory. Repeated class IDs represent distinct
        accepted annotation rows. Images absent from the association mapping
        are counted separately from images with zero accepted rows.

    Returns
    -------
    ClassDistributionReport
        Per-class image and instance counts, imbalance ratios, an image
        histogram, and co-occurrence counts for distinct classes.
    """
    images_per_class: Counter[int] = Counter()
    instances_per_class: Counter[int] = Counter()
    classes_per_image_histogram: Counter[int] = Counter()
    cooccurrence_counts: Counter[tuple[int, int]] = Counter()
    for image_class_ids in dataset.class_ids_by_image.values():
        distinct_class_ids = sorted(set(image_class_ids))
        images_per_class.update(distinct_class_ids)
        instances_per_class.update(image_class_ids)
        classes_per_image_histogram[len(distinct_class_ids)] += 1
        cooccurrence_counts.update(combinations(distinct_class_ids, 2))

    annotated_image_count = len(dataset.class_ids_by_image)
    return ClassDistributionReport(
        annotated_image_count=annotated_image_count,
        unannotated_image_count=len(dataset.image_paths) - annotated_image_count,
        images_per_class=dict(sorted(images_per_class.items())),
        instances_per_class=dict(sorted(instances_per_class.items())),
        classes_per_image_histogram=dict(sorted(classes_per_image_histogram.items())),
        cooccurrence_counts=dict(sorted(cooccurrence_counts.items())),
        image_imbalance_ratio=_imbalance_ratio(images_per_class),
        instance_imbalance_ratio=_imbalance_ratio(instances_per_class),
    )


def _render_table(
    headings: Sequence[str], rows: Iterable[Sequence[str | int]]
) -> str:
    """Render a compact HTML table for notebook display."""
    header = "".join(f'<th scope="col">{escape(heading)}</th>' for heading in headings)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"


def _format_ratio(ratio: float | None, counts: Mapping[int, int]) -> str:
    """Format an imbalance ratio with the class IDs at each extreme."""
    if ratio is None:
        return "Undefined"

    extremes = []
    extreme_counts = (("Max", max(counts.values())), ("Min", min(counts.values())))
    for label, extreme_count in extreme_counts:
        class_ids = ", ".join(
            str(class_id)
            for class_id, count in counts.items()
            if count == extreme_count
        )
        extremes.append(f"{label} {extreme_count} (class IDs {class_ids})")
    return f"{ratio:.2f} · " + " · ".join(extremes)


def render_class_distribution_report(report: ClassDistributionReport) -> str:
    """Render a class distribution report as notebook-ready HTML.

    Parameters
    ----------
    report : ClassDistributionReport
        Distribution to display.

    Returns
    -------
    str
        Coverage, imbalance ratios with their class extremes, class statistics,
        histogram, and a symmetric co-occurrence table with per-class image
        counts on the diagonal.
    """
    image_ratio = _format_ratio(report.image_imbalance_ratio, report.images_per_class)
    instance_ratio = _format_ratio(
        report.instance_imbalance_ratio, report.instances_per_class
    )
    parts = [
        f"<p>Images with associated annotations: {report.annotated_image_count}<br>"
        f"Images without associated annotations: {report.unannotated_image_count}</p>",
        f"<p>Image imbalance ratio: {image_ratio}<br>"
        f"Instance imbalance ratio: {instance_ratio}</p>",
    ]
    class_ids = tuple(report.images_per_class)
    if class_ids:
        image_percentages = report.image_percentages_per_class
        parts.append("<h4>Representation by class</h4>")
        parts.append(
            _render_table(
                ("Class ID", "Images", "% of associated images", "Instances"),
                (
                    (
                        class_id,
                        report.images_per_class[class_id],
                        f"{image_percentages[class_id]:.2f}%",
                        report.instances_per_class[class_id],
                    )
                    for class_id in class_ids
                ),
            )
        )
    else:
        parts.append("<p>No classes were observed in the parsed annotations.</p>")

    if report.classes_per_image_histogram:
        parts.append("<h4>Classes per image</h4>")
        parts.append(
            _render_table(
                ("Distinct classes", "Images"),
                report.classes_per_image_histogram.items(),
            )
        )

    if class_ids:
        parts.append("<h4>Class co-occurrence (images)</h4>")
        parts.append(
            _render_table(
                ("Class ID", *map(str, class_ids)),
                (
                    (
                        row_class_id,
                        *(
                            report.images_with_classes(row_class_id, column_class_id)
                            for column_class_id in class_ids
                        ),
                    )
                    for row_class_id in class_ids
                ),
            )
        )
    return "\n".join(parts)
