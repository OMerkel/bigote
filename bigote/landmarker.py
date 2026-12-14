"""MediaPipe Face Landmarker setup and facial-point extraction."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Protocol

import cv2

Point = tuple[int, int]


class _NormalizedLandmark(Protocol):
    """Coordinates exposed by a MediaPipe normalized landmark."""

    @property
    def x(self) -> float | None:
        """Return the normalized horizontal coordinate."""
        ...

    @property
    def y(self) -> float | None:
        """Return the normalized vertical coordinate."""
        ...


class FaceLandmarker(Protocol):
    """The typed landmarker operations used by the application."""

    def detect_for_video(
        self, image: object, timestamp_ms: int
    ) -> Sequence[Sequence[_NormalizedLandmark]]:
        """Return normalized face landmarks for a timestamped frame."""
        ...

    def close(self) -> None:
        """Release resources used by the landmarker."""
        ...


class _MediaPipeFaceLandmarker:
    """Adapt MediaPipe's untyped result object to the local protocol."""

    def __init__(self, landmarker: object) -> None:
        self._detect: Callable[[object, int], object] = getattr(
            landmarker, "detect_for_video"
        )
        self._close: Callable[[], None] = getattr(landmarker, "close")

    def detect_for_video(
        self, image: object, timestamp_ms: int
    ) -> Sequence[Sequence[_NormalizedLandmark]]:
        """Return normalized face landmarks for a timestamped frame."""
        result = self._detect(image, timestamp_ms)
        return getattr(result, "face_landmarks")

    def close(self) -> None:
        """Release resources used by MediaPipe's landmarker."""
        self._close()


@dataclass(frozen=True)
class FaceLandmarks:
    """Pixel coordinates for the facial features needed by the overlay."""

    nose: Point
    upper_lip: Point
    left_mouth: Point
    right_mouth: Point
    left_eye: Point
    right_eye: Point


def create_face_landmarker(model_path: Path) -> FaceLandmarker:
    """Create a video-mode Face Landmarker using the supplied task model."""
    try:
        tasks = import_module("mediapipe.tasks.python")
        vision = import_module("mediapipe.tasks.python.vision")
        options = vision.FaceLandmarkerOptions(
            base_options=tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        return _MediaPipeFaceLandmarker(
            vision.FaceLandmarker.create_from_options(options)
        )
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"Unable to load Face Landmarker model: {error}"
        ) from error


def detect_face_landmarks(
    landmarker: FaceLandmarker,
    frame: cv2.typing.MatLike,
    timestamp_ms: int,
) -> FaceLandmarks | None:
    """Detect one face and return pixel coordinates for facial features."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mediapipe = import_module("mediapipe")
    image = mediapipe.Image(
        image_format=mediapipe.ImageFormat.SRGB, data=rgb_frame
    )
    faces = landmarker.detect_for_video(image, timestamp_ms)
    if not faces:
        return None

    points = faces[0]
    height, width = frame.shape[:2]

    def to_pixel(index: int) -> Point:
        """Convert a normalized landmark to bounded pixel coordinates."""
        landmark = points[index]
        if landmark.x is None or landmark.y is None:
            raise RuntimeError(
                f"Face landmark {index} is missing coordinates."
            )
        x = min(max(round(landmark.x * width), 0), width - 1)
        y = min(max(round(landmark.y * height), 0), height - 1)
        return x, y

    def eye_center(first: int, second: int) -> Point:
        """Find the midpoint between an eye's two corners."""
        left, right = to_pixel(first), to_pixel(second)
        return (left[0] + right[0]) // 2, (left[1] + right[1]) // 2

    return FaceLandmarks(
        nose=to_pixel(1),
        upper_lip=to_pixel(13),
        left_mouth=to_pixel(61),
        right_mouth=to_pixel(291),
        left_eye=eye_center(33, 133),
        right_eye=eye_center(362, 263),
    )
