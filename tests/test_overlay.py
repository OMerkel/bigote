"""Focused tests for mustache overlay behavior."""

from __future__ import annotations

import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from bigote.__main__ import (
    DEFAULT_GLASSES,
    DEFAULT_GLASSES_NO_NOSE,
    DEFAULT_HANDLEBAR,
    DEFAULT_MUSTACHE,
    DEFAULT_SUNGLASSES,
    main,
)
from bigote.camera import run_camera, save_screenshot
from bigote.landmarker import FaceLandmarks, detect_face_landmarks
from bigote.overlay import apply_glasses, apply_mustache, load_mustache


class ApplyMustacheTests(unittest.TestCase):
    """Verify face absence and alpha compositing behavior."""

    def test_frame_is_returned_unchanged_when_no_face_is_detected(
        self,
    ) -> None:
        """A missing face leaves the exact input frame untouched."""
        frame = np.full((24, 32, 3), 30, dtype=np.uint8)
        mustache = np.full((5, 9, 4), 255, dtype=np.uint8)

        result = apply_mustache(frame, mustache, None)

        self.assertIs(result, frame)
        self.assertTrue(np.all(frame == 30))

    def test_overlay_is_alpha_blended_and_clipped_to_frame(self) -> None:
        """An off-screen mustache blends without changing frame shape."""
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        mustache = np.zeros((4, 8, 4), dtype=np.uint8)
        mustache[:, :, 2] = 200
        mustache[:, :, 3] = 128
        landmarks = FaceLandmarks(
            nose=(2, 4),
            upper_lip=(2, 10),
            left_mouth=(-2, 7),
            right_mouth=(6, 7),
            left_eye=(0, 3),
            right_eye=(4, 3),
        )

        result = apply_mustache(frame, mustache, landmarks)

        self.assertEqual(result.shape, frame.shape)
        self.assertFalse(np.array_equal(result, frame))
        self.assertTrue(np.all(frame == 0))
        self.assertGreater(int(result[:, :, 2].max(axis=(0, 1))), 0)
        self.assertLess(int(result[:, :, 2].max(axis=(0, 1))), 200)

    def test_mustache_is_scaled_to_130_percent_of_mouth_width(self) -> None:
        """The enlarged overlay preserves the source image's aspect ratio."""
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        mustache = np.full((10, 50, 4), 255, dtype=np.uint8)
        landmarks = FaceLandmarks(
            nose=(150, 70),
            upper_lip=(150, 90),
            left_mouth=(100, 100),
            right_mouth=(200, 100),
            left_eye=(110, 50),
            right_eye=(190, 50),
        )

        result = apply_mustache(frame, mustache, landmarks)

        rows, columns = np.nonzero(result[:, :, 0])
        self.assertEqual(
            int(columns.max(axis=0) - columns.min(axis=0) + 1), 130
        )
        self.assertEqual(int(rows.max(axis=0) - rows.min(axis=0) + 1), 26)

    def test_handlebar_can_be_scaled_to_150_percent_of_mouth_width(
        self,
    ) -> None:
        """A wider style preserves the source aspect ratio."""
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        mustache = np.full((10, 50, 4), 255, dtype=np.uint8)
        landmarks = FaceLandmarks(
            nose=(150, 70),
            upper_lip=(150, 90),
            left_mouth=(100, 100),
            right_mouth=(200, 100),
            left_eye=(110, 50),
            right_eye=(190, 50),
        )

        result = apply_mustache(frame, mustache, landmarks, 1.5)

        rows, columns = np.nonzero(result[:, :, 0])
        self.assertEqual(
            int(columns.max(axis=0) - columns.min(axis=0) + 1), 150
        )
        self.assertEqual(int(rows.max(axis=0) - rows.min(axis=0) + 1), 30)

    def test_bundled_mustache_is_a_transparent_png(self) -> None:
        """Bundled overlays contain transparent and opaque pixels."""
        assets = Path(__file__).parents[1] / "bigote" / "assets"
        for filename in (
            "mustache.png",
            "mustache_handlebar.png",
            "groucho_glasses.png",
            "groucho_glasses_no_nose.png",
            "sunglasses.png",
        ):
            with self.subTest(filename=filename):
                mustache = load_mustache(assets / filename)

                self.assertEqual(mustache.shape[2], 4)
                self.assertEqual(int(mustache[:, :, 3].min(axis=(0, 1))), 0)
                self.assertEqual(int(mustache[:, :, 3].max(axis=(0, 1))), 255)


class CameraStyleTests(unittest.TestCase):
    """Verify that the live preview cycles styles when the user presses M."""

    def test_pressing_m_switches_to_the_next_mustache_style(self) -> None:
        """The next frame uses the next style and reports it in the title."""
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        classic = np.zeros((2, 2, 4), dtype=np.uint8)
        handlebar = np.ones((2, 2, 4), dtype=np.uint8)
        camera = Mock()
        camera.isOpened.return_value = True
        camera.read.side_effect = [(True, frame), (True, frame)]
        used_styles: list[tuple[np.ndarray, float]] = []

        def capture_style(
            image: np.ndarray,
            mustache: np.ndarray,
            _landmarks: FaceLandmarks | None,
            width_scale: float,
        ) -> np.ndarray:
            used_styles.append((mustache, width_scale))
            return image

        with (
            patch("bigote.camera.cv2.VideoCapture", return_value=camera),
            patch("bigote.camera.cv2.namedWindow"),
            patch("bigote.camera.cv2.imshow"),
            patch(
                "bigote.camera.cv2.waitKey", side_effect=[ord("m"), ord("q")]
            ),
            patch("bigote.camera.cv2.setWindowTitle") as set_window_title,
            patch("bigote.camera.cv2.destroyAllWindows"),
            patch("bigote.camera.detect_face_landmarks", return_value=None),
            patch("bigote.camera.apply_mustache", side_effect=capture_style),
        ):
            run_camera(
                Mock(),
                (("Classic", classic, 1.3), ("Handlebar", handlebar, 1.5)),
                (classic,),
            )

        self.assertEqual(used_styles, [(classic, 1.3), (handlebar, 1.5)])
        set_window_title.assert_has_calls(
            [
                call(
                    "Bigote",
                    "Bigote - Classic "
                    "(M: style, G: glasses, S: save, Q: quit)",
                ),
                call(
                    "Bigote",
                    "Bigote - Handlebar "
                    "(M: style, G: glasses, S: save, Q: quit)",
                ),
            ]
        )
        camera.release.assert_called_once()

    def test_g_cycles_all_glasses_styles_and_off(self) -> None:
        """G cycles all glasses styles before returning to off."""
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        overlay = np.ones((2, 2, 4), dtype=np.uint8)
        no_nose = np.zeros((2, 2, 4), dtype=np.uint8)
        sunglasses = np.full((2, 2, 4), 2, dtype=np.uint8)
        camera = Mock()
        camera.isOpened.return_value = True
        camera.read.side_effect = [(True, frame)] * 5
        with (
            patch("bigote.camera.cv2.VideoCapture", return_value=camera),
            patch("bigote.camera.cv2.namedWindow"),
            patch("bigote.camera.cv2.imshow"),
            patch(
                "bigote.camera.cv2.waitKey",
                side_effect=[ord("g"), ord("G"), ord("g"), ord("g"), ord("q")],
            ),
            patch("bigote.camera.cv2.setWindowTitle"),
            patch("bigote.camera.cv2.destroyAllWindows"),
            patch("bigote.camera.detect_face_landmarks", return_value=None),
            patch("bigote.camera.apply_glasses", return_value=frame) as apply,
            patch(
                "bigote.camera.apply_mustache", return_value=frame
            ) as mustache,
        ):
            run_camera(
                Mock(),
                (("Handlebar", overlay, 1.5),),
                (overlay, no_nose, sunglasses),
            )

        self.assertEqual(apply.call_count, 3)
        self.assertIs(apply.call_args_list[0].args[1], overlay)
        self.assertIs(apply.call_args_list[1].args[1], no_nose)
        self.assertIs(apply.call_args_list[2].args[1], sunglasses)
        self.assertEqual(mustache.call_count, 5)
        camera.release.assert_called_once()


class ScreenshotTests(unittest.TestCase):
    """Verify screenshot contents, naming, and failure handling."""

    def test_s_saves_the_displayed_frame_as_a_jpeg(self) -> None:
        """The saved JPEG contains the displayed overlay, not the raw frame."""
        raw = np.zeros((16, 16, 3), dtype=np.uint8)
        displayed = np.full((16, 16, 3), 200, dtype=np.uint8)
        overlay = np.ones((2, 2, 4), dtype=np.uint8)
        camera = Mock()
        camera.isOpened.return_value = True
        camera.read.side_effect = [(True, raw), (True, raw)]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bigote-261209-230405.jpg"
            with (
                patch("bigote.camera.Path.cwd", return_value=Path(directory)),
                patch("bigote.camera.datetime") as clock,
                patch("bigote.camera.cv2.VideoCapture", return_value=camera),
                patch("bigote.camera.cv2.namedWindow"),
                patch("bigote.camera.cv2.imshow"),
                patch(
                    "bigote.camera.cv2.waitKey",
                    side_effect=[ord("S"), ord("q")],
                ),
                patch("bigote.camera.cv2.setWindowTitle"),
                patch("bigote.camera.cv2.destroyAllWindows"),
                patch(
                    "bigote.camera.detect_face_landmarks", return_value=None
                ),
                patch("bigote.camera.apply_mustache", return_value=displayed),
            ):
                clock.now.return_value = datetime(2026, 12, 9, 23, 4, 5)
                run_camera(Mock(), (("Handlebar", overlay, 1.5),), (overlay,))
            saved = cv2.imread(str(path))
            self.assertIsNotNone(saved)
            assert saved is not None
            self.assertEqual(saved.shape, displayed.shape)
            self.assertTrue(np.all(np.abs(saved.astype(int) - 200) <= 1))

    def test_same_second_does_not_overwrite_existing_file(self) -> None:
        """A second screenshot with the same timestamp reports a collision."""
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bigote-261209-230405.jpg"
            path.write_bytes(b"existing image")
            with (
                patch("bigote.camera.Path.cwd", return_value=Path(directory)),
                patch("bigote.camera.datetime") as clock,
                self.assertLogs("bigote.camera", level="ERROR") as messages,
            ):
                clock.now.return_value = datetime(2026, 12, 9, 23, 4, 5)
                save_screenshot(frame)
            self.assertEqual(path.read_bytes(), b"existing image")
            self.assertIn("already exists", messages.output[0])

    def test_failed_jpeg_encoding_is_reported(self) -> None:
        """Encoding failures are reported without creating a screenshot."""
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        with TemporaryDirectory() as directory:
            with (
                patch("bigote.camera.Path.cwd", return_value=Path(directory)),
                patch(
                    "bigote.camera.cv2.imencode", return_value=(False, None)
                ),
                self.assertLogs("bigote.camera", level="ERROR") as messages,
            ):
                save_screenshot(frame)
            self.assertEqual(list(Path(directory).iterdir()), [])
            self.assertIn("Unable to encode screenshot", messages.output[0])


class GlassesOverlayTests(unittest.TestCase):
    """Verify glasses placement and no-face behavior."""

    def test_no_nose_asset_preserves_glasses_and_clears_nose(self) -> None:
        """Only nose pixels become transparent in the alternate asset."""
        original = load_mustache(DEFAULT_GLASSES)
        alternate = load_mustache(DEFAULT_GLASSES_NO_NOSE)
        nose = (original[:, :, 2] > 60) & (original[:, :, 3] > 0)
        self.assertEqual(original.shape, alternate.shape)
        self.assertTrue(np.any(nose))
        np.testing.assert_array_equal(alternate[~nose], original[~nose])
        self.assertTrue(np.all(alternate[:, :, 3][nose] == 0))

    def test_glasses_are_centered_and_scaled_to_eye_distance(self) -> None:
        """An upright overlay spans 2.4 times the eye-center distance."""
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        glasses = np.full((20, 40, 4), 255, dtype=np.uint8)
        landmarks = FaceLandmarks(
            nose=(150, 100),
            upper_lip=(150, 120),
            left_mouth=(125, 130),
            right_mouth=(175, 130),
            left_eye=(120, 80),
            right_eye=(180, 80),
        )

        result = apply_glasses(frame, glasses, landmarks)

        rows, columns = np.nonzero(result[:, :, 0])
        self.assertEqual(
            (int(columns.min(axis=0)), int(columns.max(axis=0))), (78, 221)
        )
        self.assertEqual(
            (int(rows.min(axis=0)), int(rows.max(axis=0))), (44, 115)
        )
        self.assertTrue(np.all(frame == 0))

    def test_glasses_do_not_change_frame_without_face(self) -> None:
        """No detected face leaves the input frame untouched."""
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        glasses = np.full((10, 20, 4), 255, dtype=np.uint8)
        self.assertIs(apply_glasses(frame, glasses, None), frame)

    def test_eye_centers_are_derived_from_detected_eye_corners(self) -> None:
        """Eye landmarks are converted to pixels for positioning glasses."""
        points = [SimpleNamespace(x=0.0, y=0.0) for _ in range(363)]
        points[33] = SimpleNamespace(x=0.1, y=0.2)
        points[133] = SimpleNamespace(x=0.3, y=0.4)
        points[362] = SimpleNamespace(x=0.7, y=0.4)
        points[263] = SimpleNamespace(x=0.9, y=0.2)
        landmarker = Mock()
        landmarker.detect_for_video.return_value = [points]

        landmarks = detect_face_landmarks(
            landmarker, np.zeros((100, 100, 3), dtype=np.uint8), 0
        )

        self.assertIsNotNone(landmarks)
        assert landmarks is not None
        self.assertEqual(landmarks.left_eye, (20, 30))
        self.assertEqual(landmarks.right_eye, (80, 30))

    def test_missing_landmark_coordinates_are_reported(self) -> None:
        """A missing coordinate is reported rather than silently used."""
        points = [SimpleNamespace(x=0.5, y=0.5) for _ in range(363)]
        points[1] = SimpleNamespace(x=None, y=0.5)
        landmarker = Mock()
        landmarker.detect_for_video.return_value = [points]

        with self.assertRaisesRegex(RuntimeError, "landmark 1"):
            detect_face_landmarks(
                landmarker, np.zeros((20, 20, 3), dtype=np.uint8), 0
            )


class DefaultStyleTests(unittest.TestCase):
    """Verify which mustache is selected when the application starts."""

    def test_handlebar_is_first_and_classic_remains_available(self) -> None:
        """The application starts with the bundled handlebar, then classic."""
        handlebar = np.ones((2, 2, 4), dtype=np.uint8)
        classic = np.zeros((2, 2, 4), dtype=np.uint8)
        glasses = np.ones((2, 2, 4), dtype=np.uint8)
        landmarker = Mock()
        with TemporaryDirectory() as directory:
            model = Path(directory) / "model.task"
            model.touch()
            with (
                patch(
                    "bigote.__main__.load_mustache",
                    side_effect=[
                        handlebar,
                        classic,
                        glasses,
                        glasses,
                        glasses,
                    ],
                ) as load_image,
                patch(
                    "bigote.__main__.create_face_landmarker",
                    return_value=landmarker,
                ),
                patch("bigote.__main__.run_camera") as run_preview,
            ):
                result = main(["--model", str(model)])

        self.assertEqual(result, 0)
        self.assertEqual(
            load_image.call_args_list,
            [
                call(DEFAULT_HANDLEBAR),
                call(DEFAULT_MUSTACHE),
                call(DEFAULT_GLASSES),
                call(DEFAULT_GLASSES_NO_NOSE),
                call(DEFAULT_SUNGLASSES),
            ],
        )
        styles = run_preview.call_args.args[1]
        self.assertEqual(styles[0][0], "Handlebar")
        self.assertIs(styles[0][1], handlebar)
        self.assertEqual(styles[1][0], "Classic")
        self.assertIs(styles[1][1], classic)
        self.assertEqual(len(run_preview.call_args.args[2]), 3)
        self.assertIs(run_preview.call_args.args[2][0], glasses)
        self.assertIs(run_preview.call_args.args[2][1], glasses)
        self.assertIs(run_preview.call_args.args[2][2], glasses)
        landmarker.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
