"""Mustache PNG loading, geometric alignment, and alpha compositing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray


class LandmarkPositions(Protocol):
    """Facial points used to position visual overlays."""

    @property
    def nose(self) -> tuple[int, int]:
        """Return the nose position."""
        ...

    @property
    def upper_lip(self) -> tuple[int, int]:
        """Return the upper-lip position."""
        ...

    @property
    def left_mouth(self) -> tuple[int, int]:
        """Return the left mouth corner."""
        ...

    @property
    def right_mouth(self) -> tuple[int, int]:
        """Return the right mouth corner."""
        ...

    @property
    def left_eye(self) -> tuple[int, int]:
        """Return the left eye center."""
        ...

    @property
    def right_eye(self) -> tuple[int, int]:
        """Return the right eye center."""
        ...


def load_mustache(path: Path) -> NDArray[np.uint8 | np.uint16]:
    """Load a PNG overlay and reject missing images or images without alpha."""
    if not path.is_file():
        raise FileNotFoundError(f"Overlay image not found: {path}")
    if path.suffix.lower() != ".png":
        raise ValueError(f"Overlay image must be a PNG file: {path}")

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Unable to read overlay PNG: {path}")
    if image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(f"Overlay PNG must contain an alpha channel: {path}")
    if image.dtype == np.uint8:
        return np.asarray(image, dtype=np.uint8)
    if image.dtype == np.uint16:
        return np.asarray(image, dtype=np.uint16)
    raise ValueError(f"Overlay PNG has an unsupported channel depth: {path}")


def apply_mustache(
    frame: cv2.typing.MatLike,
    mustache: cv2.typing.MatLike,
    landmarks: LandmarkPositions | None,
    width_scale: float = 1.3,
) -> cv2.typing.MatLike:
    """Overlay a mustache, leaving the input unchanged without a face."""
    if landmarks is None:
        return frame

    mouth_dx = landmarks.right_mouth[0] - landmarks.left_mouth[0]
    mouth_dy = landmarks.right_mouth[1] - landmarks.left_mouth[1]
    mouth_width = math.hypot(mouth_dx, mouth_dy)
    if mouth_width < 2:
        return frame

    source_height, source_width = mustache.shape[:2]
    if source_height < 1 or source_width < 1:
        return frame

    target_width = max(round(mouth_width * width_scale), 1)
    target_height = max(round(source_height * target_width / source_width), 1)
    resized = cv2.resize(
        mustache, (target_width, target_height), interpolation=cv2.INTER_AREA
    )
    rotated = _rotate_overlay(
        resized, math.degrees(math.atan2(mouth_dy, mouth_dx))
    )

    center_x = round((landmarks.left_mouth[0] + landmarks.right_mouth[0]) / 2)
    center_y = round((landmarks.nose[1] + landmarks.upper_lip[1]) / 2)
    return _blend_at(frame, rotated, center_x, center_y)


def apply_glasses(
    frame: cv2.typing.MatLike,
    glasses: cv2.typing.MatLike,
    landmarks: LandmarkPositions | None,
) -> cv2.typing.MatLike:
    """Place glasses over the eyes, following their angle."""
    if landmarks is None:
        return frame

    eye_dx = landmarks.right_eye[0] - landmarks.left_eye[0]
    eye_dy = landmarks.right_eye[1] - landmarks.left_eye[1]
    eye_distance = math.hypot(eye_dx, eye_dy)
    if eye_distance < 2:
        return frame

    height, width = glasses.shape[:2]
    if not height or not width:
        return frame

    target_width = max(round(eye_distance * 2.4), 1)
    target_height = max(round(height * target_width / width), 1)
    resized = cv2.resize(
        glasses, (target_width, target_height), interpolation=cv2.INTER_AREA
    )
    rotated = _rotate_overlay(
        resized, math.degrees(math.atan2(eye_dy, eye_dx))
    )
    center_x = round((landmarks.left_eye[0] + landmarks.right_eye[0]) / 2)
    center_y = round((landmarks.left_eye[1] + landmarks.right_eye[1]) / 2)
    return _blend_at(frame, rotated, center_x, center_y)


def _rotate_overlay(
    overlay: cv2.typing.MatLike, angle_degrees: float
) -> cv2.typing.MatLike:
    """Rotate a BGRA overlay without cropping its corners."""
    height, width = overlay.shape[:2]
    matrix = np.asarray(
        cv2.getRotationMatrix2D(
            (width / 2, height / 2), -angle_degrees, 1.0
        ),
        dtype=np.float64,
    )
    cosine = abs(matrix[0, 0])
    sine = abs(matrix[0, 1])
    rotated_width = max(round(height * sine + width * cosine), 1)
    rotated_height = max(round(height * cosine + width * sine), 1)
    matrix[0, 2] += rotated_width / 2 - width / 2
    matrix[1, 2] += rotated_height / 2 - height / 2
    return cv2.warpAffine(
        overlay,
        matrix,
        (rotated_width, rotated_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def _blend_at(
    frame: cv2.typing.MatLike,
    overlay: cv2.typing.MatLike,
    center_x: int,
    center_y: int,
) -> cv2.typing.MatLike:
    """Alpha-blend the visible part of a BGRA image into a BGR frame."""
    clipped = _overlap_slices(frame, overlay, center_x, center_y)
    if clipped is None:
        return frame

    frame_slices, overlay_slices = clipped
    visible_overlay = overlay[overlay_slices]
    alpha = visible_overlay[:, :, 3:4].astype(np.float32) / 255.0
    if not np.any(alpha):
        return frame

    output = np.asarray(frame).copy()
    region = output[frame_slices]
    colors = visible_overlay[:, :, :3].astype(np.float32)
    region[:] = (
        colors * alpha + region.astype(np.float32) * (1.0 - alpha)
    ).astype(np.uint8)
    return output


def _overlap_slices(
    frame: cv2.typing.MatLike,
    overlay: cv2.typing.MatLike,
    center_x: int,
    center_y: int,
) -> tuple[tuple[slice, slice], tuple[slice, slice]] | None:
    """Return matching frame and overlay slices, clipped to their overlap."""
    frame_height, frame_width = frame.shape[:2]
    overlay_height, overlay_width = overlay.shape[:2]
    left = center_x - overlay_width // 2
    top = center_y - overlay_height // 2
    frame_y = slice(max(top, 0), min(top + overlay_height, frame_height))
    frame_x = slice(max(left, 0), min(left + overlay_width, frame_width))
    if frame_y.start >= frame_y.stop or frame_x.start >= frame_x.stop:
        return None

    overlay_y = slice(frame_y.start - top, frame_y.stop - top)
    overlay_x = slice(frame_x.start - left, frame_x.stop - left)
    return (frame_y, frame_x), (overlay_y, overlay_x)
