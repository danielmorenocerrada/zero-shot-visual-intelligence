"""Shared output types for text-prompted object detection."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    """Represent one object detected in an image.

    Attributes
    ----------
    bounding_box : tuple[float, float, float, float]
        Box as ``(x_min, y_min, x_max, y_max)`` in original-image pixels,
        with the origin at the top-left corner.
    category : str
        Text label for the detected object.
    score : float
        Engine-specific confidence in the closed interval [0, 1]. Scores
        are not necessarily calibrated or comparable across engines.
    """

    bounding_box: tuple[float, float, float, float]
    category: str
    score: float
