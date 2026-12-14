"""Application entry point and dependency orchestration."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from bigote.camera import run_camera
from bigote.landmarker import create_face_landmarker
from bigote.overlay import load_mustache

LOGGER = logging.getLogger(__name__)
DEFAULT_MODEL = Path("models") / "face_landmarker.task"
ASSETS_DIRECTORY = Path(__file__).parent / "assets"
DEFAULT_MUSTACHE = ASSETS_DIRECTORY / "mustache.png"
DEFAULT_HANDLEBAR = ASSETS_DIRECTORY / "mustache_handlebar.png"
DEFAULT_GLASSES = ASSETS_DIRECTORY / "groucho_glasses.png"
DEFAULT_GLASSES_NO_NOSE = ASSETS_DIRECTORY / "groucho_glasses_no_nose.png"
DEFAULT_SUNGLASSES = ASSETS_DIRECTORY / "sunglasses.png"


def _parse_arguments(
    arguments: Sequence[str] | None = None,
) -> argparse.Namespace:
    """Parse command-line options for model, mustache, and camera selection."""
    parser = argparse.ArgumentParser(
        description=(
            "Show a real-time mustache overlay on faces from your webcam."
        )
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help=(
            f"MediaPipe Face Landmarker model file (default: {DEFAULT_MODEL})"
        ),
    )
    parser.add_argument(
        "--mustache",
        type=Path,
        default=DEFAULT_MUSTACHE,
        help="Classic mustache PNG (default: bundled classic style)",
    )
    parser.add_argument(
        "--handlebar",
        type=Path,
        default=DEFAULT_HANDLEBAR,
        help="Handlebar mustache PNG (default: bundled handlebar style)",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="OpenCV camera index (default: 0)",
    )
    return parser.parse_args(arguments)


def main(arguments: Sequence[str] | None = None) -> int:
    """Validate inputs, create services, and run the webcam loop."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s: %(message)s"
    )
    options = _parse_arguments(arguments)

    if not options.model.is_file():
        LOGGER.error(
            "Face Landmarker model not found at %s. See README.md for "
            "download instructions or pass --model.",
            options.model,
        )
        return 2

    try:
        mustaches = (
            ("Handlebar", load_mustache(options.handlebar), 1.5),
            ("Classic", load_mustache(options.mustache), 1.3),
        )
        glasses = (
            load_mustache(DEFAULT_GLASSES),
            load_mustache(DEFAULT_GLASSES_NO_NOSE),
            load_mustache(DEFAULT_SUNGLASSES),
        )
        landmarker = create_face_landmarker(options.model)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        LOGGER.error("%s", error)
        return 2

    try:
        run_camera(landmarker, mustaches, glasses, options.camera_index)
    except RuntimeError as error:
        LOGGER.error("%s", error)
        return 1
    finally:
        landmarker.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
