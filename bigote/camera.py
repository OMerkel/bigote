"""OpenCV webcam capture and display loop."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import cv2

from bigote.landmarker import detect_face_landmarks
from bigote.overlay import apply_glasses, apply_mustache

if TYPE_CHECKING:
    from bigote.landmarker import FaceLandmarker

WINDOW_NAME = "Bigote"
LOGGER = logging.getLogger(__name__)


def save_screenshot(frame: cv2.typing.MatLike) -> None:
    """Save the displayed frame as a timestamped JPEG without overwriting."""
    path = Path.cwd() / datetime.now().strftime("bigote-%y%m%d-%H%M%S.jpg")
    try:
        success, encoded = cv2.imencode(".jpg", frame)
        if not success:
            LOGGER.error("Unable to encode screenshot: %s", path)
            return
        with path.open("xb") as screenshot:
            screenshot.write(encoded.tobytes())
    except FileExistsError:
        LOGGER.error("Screenshot already exists; not overwriting: %s", path)
        return
    except (OSError, cv2.error) as error:
        LOGGER.error("Unable to save screenshot %s: %s", path, error)
        return
    LOGGER.info("Screenshot saved: %s", path)


def run_camera(
    landmarker: FaceLandmarker,
    mustaches: Sequence[tuple[str, cv2.typing.MatLike, float]],
    glasses: Sequence[cv2.typing.MatLike],
    camera_index: int = 0,
) -> None:
    """Capture frames; M cycles mustaches, G cycles glasses and S saves."""
    if not mustaches:
        raise ValueError("At least one mustache style is required.")

    camera: cv2.VideoCapture = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Unable to open webcam at camera index {camera_index}. "
            "Check camera connection and permissions."
        )

    last_timestamp_ms = -1
    selected_style = 0
    selected_glasses = 0
    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setWindowTitle(
            WINDOW_NAME,
            f"Bigote - {mustaches[selected_style][0]} "
            "(M: style, G: glasses, S: save, Q: quit)",
        )
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Unable to read a frame from the webcam.")

            timestamp_ms = max(
                time.monotonic_ns() // 1_000_000, last_timestamp_ms + 1
            )
            last_timestamp_ms = timestamp_ms
            landmarks = detect_face_landmarks(landmarker, frame, timestamp_ms)
            style = mustaches[selected_style]
            if selected_glasses:
                frame = apply_glasses(
                    frame, glasses[selected_glasses - 1], landmarks
                )
            displayed_frame = apply_mustache(
                frame, style[1], landmarks, style[2]
            )
            cv2.imshow(WINDOW_NAME, displayed_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("m"), ord("M")):
                selected_style = (selected_style + 1) % len(mustaches)
                cv2.setWindowTitle(
                    WINDOW_NAME,
                    f"Bigote - {mustaches[selected_style][0]} "
                    "(M: style, G: glasses, S: save, Q: quit)",
                )
            elif key in (ord("g"), ord("G")):
                selected_glasses = (selected_glasses + 1) % (len(glasses) + 1)
            elif key in (ord("s"), ord("S")):
                save_screenshot(displayed_frame)
            elif key in (ord("q"), ord("Q")):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
