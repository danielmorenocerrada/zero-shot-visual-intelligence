"""Measure image dimensions, channels, and pixel intensity distributions."""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from html import escape
from pathlib import Path
from statistics import median

import numpy as np
from numpy.typing import NDArray
from PIL import Image


INTENSITY_LEVEL_COUNT = 256
IMAGE_METRIC_BIN_COUNT = 16
RGB_CHANNELS = (("Red", "#b6333f"), ("Green", "#247852"), ("Blue", "#2e62b1"))


@dataclass(frozen=True)
class ImageMeasurements:
    """Stored dimensions, original bands, and 8-bit grayscale statistics."""

    path: Path
    width: int
    height: int
    mode: str
    channel_count: int
    brightness: float
    contrast: float

    @property
    def aspect_ratio(self) -> Fraction:
        """Return the reduced width-to-height ratio."""
        return Fraction(self.width, self.height)


@dataclass(frozen=True)
class ImageReadFailure:
    """A file excluded from aggregation because its image could not be read."""

    path: Path
    reason: str


@dataclass(frozen=True)
class IntensitySummary:
    """Extrema and median across images for a grayscale metric.

    Each extreme identifies the first image with that value in input order.
    """

    minimum: float
    minimum_path: Path
    median: float
    maximum: float
    maximum_path: Path


@dataclass(frozen=True)
class ImageStatisticsReport:
    """Per-image measurements, file failures, and aggregates over successes.

    Resolution keys are (width, height) in pixels. Mode keys are (Pillow mode,
    band count). The RGB histogram has shape (3, 256), in red, green, blue order.
    Each row contains fractions that sum to one, with equal weight per image.
    Pixel aggregates are ``None`` when no images could be measured.
    """

    images: tuple[ImageMeasurements, ...]
    failures: tuple[ImageReadFailure, ...]
    resolution_counts: Mapping[tuple[int, int], int]
    aspect_ratio_counts: Mapping[Fraction, int]
    mode_channel_counts: Mapping[tuple[str, int], int]
    brightness: IntensitySummary | None
    contrast: IntensitySummary | None
    rgb_histogram: NDArray[np.float64] | None


def _convert_to_rgb(image: Image.Image) -> Image.Image:
    """Return RGB pixels with any transparency composited over white."""
    if not image.has_transparency_data:
        return image.convert("RGB")

    with (
        image.convert("RGBA") as foreground,
        Image.new("RGBA", image.size, "white") as background,
    ):
        background.alpha_composite(foreground)
        return background.convert("RGB")


def _measure_image(path: Path) -> tuple[ImageMeasurements, NDArray[np.float64]]:
    """Read the first frame and return measurements plus its normalized RGB bins."""
    with Image.open(path) as image:
        width, height = image.size
        mode = image.mode
        channel_count = len(image.getbands())
        with _convert_to_rgb(image) as rgb, rgb.convert("L") as grayscale:
            rgb_counts = np.asarray(rgb.histogram(), dtype=np.float64)
            grayscale_counts = np.asarray(grayscale.histogram(), dtype=np.float64)

    pixel_count = width * height
    rgb_histogram = rgb_counts.reshape(len(RGB_CHANNELS), INTENSITY_LEVEL_COUNT)
    rgb_histogram /= pixel_count
    grayscale_frequencies = grayscale_counts / pixel_count
    intensities = np.arange(INTENSITY_LEVEL_COUNT, dtype=np.float64)
    brightness = float(np.dot(grayscale_frequencies, intensities))
    variance = np.dot(grayscale_frequencies, (intensities - brightness) ** 2)
    return (
        ImageMeasurements(
            path=path,
            width=width,
            height=height,
            mode=mode,
            channel_count=channel_count,
            brightness=brightness,
            contrast=float(np.sqrt(variance)),
        ),
        rgb_histogram,
    )


def _summarize_intensity(
    measurements: Iterable[tuple[float, Path]],
) -> IntensitySummary | None:
    """Summarize per-image metric values and keep the paths at the extremes."""
    readings = tuple(measurements)
    if not readings:
        return None

    minimum, minimum_path = min(readings, key=lambda reading: reading[0])
    maximum, maximum_path = max(readings, key=lambda reading: reading[0])
    median_value = median(metric for metric, _ in readings)
    return IntensitySummary(
        minimum, minimum_path, median_value, maximum, maximum_path
    )


def summarize_image_statistics(image_paths: Iterable[Path]) -> ImageStatisticsReport:
    """Analyze image files independently of annotation data.

    Parameters
    ----------
    image_paths : iterable of pathlib.Path
        Files to process in input order. For multi-frame files, statistics
        describe the first frame. Sizes use the stored orientation.

    Returns
    -------
    ImageStatisticsReport
        Per-image measurements, grouped counts, pixel aggregates, and read
        failures. Unreadable files are excluded from all aggregates. Brightness
        is the mean 8-bit grayscale intensity and contrast is its population
        standard deviation. Pixels with transparency are composited over white.
    """
    images: list[ImageMeasurements] = []
    failures: list[ImageReadFailure] = []
    histogram_sum = np.zeros((len(RGB_CHANNELS), INTENSITY_LEVEL_COUNT))
    for path in image_paths:
        try:
            measurements, histogram = _measure_image(path)
        except (
            OSError,
            EOFError,
            ValueError,
            SyntaxError,
            Image.DecompressionBombError,
        ) as error:
            failures.append(ImageReadFailure(path, str(error) or type(error).__name__))
            continue
        images.append(measurements)
        histogram_sum += histogram

    image_count = len(images)
    return ImageStatisticsReport(
        images=tuple(images),
        failures=tuple(failures),
        resolution_counts=Counter((image.width, image.height) for image in images),
        aspect_ratio_counts=Counter(image.aspect_ratio for image in images),
        mode_channel_counts=Counter(
            (image.mode, image.channel_count) for image in images
        ),
        brightness=_summarize_intensity(
            (image.brightness, image.path) for image in images
        ),
        contrast=_summarize_intensity((image.contrast, image.path) for image in images),
        rgb_histogram=histogram_sum / image_count if image_count else None,
    )


def _render_table(
    headings: Sequence[str], rows: Iterable[Sequence[str | int]]
) -> str:
    """Render summary rows as a notebook table, escaping file names and errors."""
    header = "".join(f'<th scope="col">{escape(heading)}</th>' for heading in headings)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"


def _render_histogram_plot(bars: str, axis_label: str, upper_bound: str) -> str:
    """Lay out histogram bars and label their horizontal scale."""
    return (
        '<div style="display:flex;align-items:flex-end;height:4rem;'
        f'max-width:48rem;border-bottom:1px solid currentColor">{bars}</div>'
        '<div style="display:flex;justify-content:space-between;max-width:48rem">'
        f"<span>0</span><span>{axis_label}</span><span>{upper_bound}</span></div>"
    )


def _render_image_metric_histogram(
    label: str, readings: Sequence[float], upper_bound: float
) -> str:
    """Count images in equal-width bins across the metric's 8-bit range."""
    counts, bin_edges = np.histogram(
        np.clip(readings, 0, upper_bound),
        bins=IMAGE_METRIC_BIN_COUNT,
        range=(0, upper_bound),
    )
    peak = int(counts.max())
    bin_rows = tuple(
        (f"{lower:.2f}–{upper:.2f}", int(count))
        for lower, upper, count in zip(
            bin_edges[:-1], bin_edges[1:], counts, strict=True
        )
    )
    bars = "".join(
        f'<span title="{interval}: {count}" '
        f'style="flex:1;height:{count / peak:.2%};'
        'background:#2e62b1;outline:1px solid Canvas"></span>'
        for interval, count in bin_rows
    )
    return "\n".join(
        (
            f"<h4>{label} distribution</h4>",
            f"<p>Images per bin. Vertical scale from 0 to {peak}.</p>",
            _render_histogram_plot(bars, label, f"{upper_bound:g}"),
            "<details><summary>Bin counts</summary>",
            _render_table((f"{label} range", "Images"), bin_rows),
            "</details>",
        )
    )


def _render_rgb_histogram(histogram: NDArray[np.float64]) -> str:
    """Render RGB histograms on a shared vertical scale in notebook HTML."""
    peak = float(histogram.max())
    panels = [
        "<h4>RGB histogram</h4>",
        f"<p>Average pixel share per intensity and channel. "
        f"Shared vertical scale from 0% to {peak:.2%}.</p>",
    ]
    for (channel, color), frequencies in zip(RGB_CHANNELS, histogram, strict=True):
        bars = "".join(
            f'<span title="Intensity {level}: {frequency:.2%}" '
            f'style="flex:1;height:{frequency / peak:.2%};background:{color}"></span>'
            for level, frequency in enumerate(frequencies)
        )
        panels.append(f"<p><strong>{channel}</strong></p>")
        panels.append(_render_histogram_plot(bars, "Intensity", "255"))
    return "\n".join(panels)


def render_image_statistics_report(report: ImageStatisticsReport) -> str:
    """Render the statistics, file extremes, and failure details as notebook HTML.

    Parameters
    ----------
    report : ImageStatisticsReport
        Image statistics for the directory being analyzed.

    Returns
    -------
    str
        HTML with intensity summaries, per-image histograms, an RGB histogram,
        and file issues.
    """
    parts = [
        f"<p>Images analyzed: {len(report.images)}<br>"
        f"Image read failures: {len(report.failures)}</p>"
    ]
    if report.images:
        parts.extend(
            (
                "<h4>Resolution</h4>",
                _render_table(
                    ("Width (px)", "Height (px)", "Images"),
                    (
                        (width, height, count)
                        for (width, height), count in sorted(
                            report.resolution_counts.items()
                        )
                    ),
                ),
                "<h4>Aspect ratio</h4>",
                _render_table(
                    ("Width : Height", "Images"),
                    (
                        (f"{ratio.numerator}:{ratio.denominator}", count)
                        for ratio, count in sorted(report.aspect_ratio_counts.items())
                    ),
                ),
                "<h4>Image modes and channels</h4>",
                _render_table(
                    ("Mode", "Channels", "Images"),
                    (
                        (mode, channel_count, count)
                        for (mode, channel_count), count in sorted(
                            report.mode_channel_counts.items()
                        )
                    ),
                ),
            )
        )
    else:
        parts.append("<p>No images could be analyzed.</p>")

    if report.brightness is not None and report.contrast is not None:
        parts.append("<h4>Brightness and contrast (8-bit grayscale)</h4>")
        parts.append(
            _render_table(
                ("Metric", "Min", "Min file", "Median", "Max", "Max file"),
                (
                    (
                        label,
                        f"{summary.minimum:.2f}",
                        str(summary.minimum_path),
                        f"{summary.median:.2f}",
                        f"{summary.maximum:.2f}",
                        str(summary.maximum_path),
                    )
                    for label, summary in (
                        ("Brightness", report.brightness),
                        ("Contrast", report.contrast),
                    )
                ),
            )
        )
        maximum_intensity = INTENSITY_LEVEL_COUNT - 1
        parts.append(
            _render_image_metric_histogram(
                "Brightness",
                [image.brightness for image in report.images],
                maximum_intensity,
            )
        )
        parts.append(
            _render_image_metric_histogram(
                "Contrast",
                [image.contrast for image in report.images],
                # The largest standard deviation occurs with half the pixels
                # at each endpoint of the intensity range.
                maximum_intensity / 2,
            )
        )
    if report.rgb_histogram is not None:
        parts.append(_render_rgb_histogram(report.rgb_histogram))
    if report.failures:
        parts.extend(
            (
                "<details><summary>Image read failure details</summary>",
                _render_table(
                    ("File", "Reason"),
                    (
                        (str(failure.path), failure.reason)
                        for failure in report.failures
                    ),
                ),
                "</details>",
            )
        )
    return "\n".join(parts)
