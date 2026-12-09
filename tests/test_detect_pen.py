"""Control-flow checks; real model/video inference is a separate smoke check."""

import contextlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import detect_pen


class DetectorTests(unittest.TestCase):
    def cv2_stub(self):
        cv2 = MagicMock()
        cv2.error = type("OpenCVError", (Exception,), {})
        cv2.VideoCapture.return_value.isOpened.return_value = True
        cv2.getWindowProperty.return_value = 1
        return cv2

    def frame(self):
        return SimpleNamespace(shape=(240, 320, 3))

    def boxes(self):
        boxes = MagicMock()
        boxes.__len__.return_value = 1
        boxes.xyxy.cpu.return_value.tolist.return_value = [[20, 80, 120, 180]]
        boxes.conf.cpu.return_value.tolist.return_value = [0.875]
        return boxes

    def test_cli_defaults_and_overrides(self):
        args = detect_pen.parse_args([])
        self.assertEqual((args.camera, args.prompt, args.conf, args.imgsz),
                         (0, "ballpoint pen", 0.25, 640))
        args = detect_pen.parse_args(["--camera", "2", "--prompt", "felt-tip marker",
                                      "--conf", "0.1", "--imgsz", "320"])
        self.assertEqual((args.camera, args.prompt, args.conf, args.imgsz),
                         (2, "felt-tip marker", 0.1, 320))

    def test_cli_rejects_invalid_settings(self):
        for argv in (["--conf", "nan"], ["--conf", "1.1"], ["--imgsz", "0"],
                     ["--prompt", " "], ["--camera", "-1"], ["--no-display"],
                     ["--camera", "0", "--video", "clip.avi"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    detect_pen.parse_args(argv)
                self.assertEqual(error.exception.code, 2)

    def test_model_weights_cpu_and_single_prompt_configuration(self):
        package = MagicMock()
        with patch.dict("sys.modules", {"ultralytics": package}):
            model = detect_pen.load_model("ballpoint pen")
        package.YOLOE.assert_called_once_with("yoloe-11s-seg.pt")
        model.to.assert_called_once_with("cpu")
        model.set_classes.assert_called_once_with(["ballpoint pen"])

    def test_boxes_confidence_and_box_centre(self):
        cv2 = self.cv2_stub()
        count = detect_pen.draw_detections(
            cv2, self.frame(), SimpleNamespace(boxes=self.boxes()), "ballpoint pen"
        )
        self.assertEqual(count, 1)
        self.assertEqual(cv2.rectangle.call_args.args[1:3], ((20, 80), (120, 180)))
        self.assertEqual(cv2.circle.call_args.args[1], (70, 130))
        self.assertEqual(cv2.putText.call_args.args[1], "ballpoint pen 0.88")

    def test_no_boxes_carried_into_next_frame(self):
        cv2 = self.cv2_stub()
        capture = cv2.VideoCapture.return_value
        capture.read.side_effect = [(True, self.frame()), (True, self.frame()), (False, None)]
        model = MagicMock()
        model.predict.side_effect = [[SimpleNamespace(boxes=self.boxes())],
                                     [SimpleNamespace(boxes=[])]]
        args = detect_pen.parse_args(["--video", "clip.avi", "--no-display"])
        with patch.dict("sys.modules", {"cv2": cv2}), \
                patch.object(detect_pen.Path, "is_file", return_value=True), \
                patch.object(detect_pen, "load_model", return_value=model) as load:
            detect_pen.run(args)
        load.assert_called_once_with("ballpoint pen")
        self.assertEqual(model.predict.call_count, 2)
        self.assertEqual(cv2.rectangle.call_count, 1)
        self.assertEqual(cv2.circle.call_count, 1)
        labels = [call.args[1] for call in cv2.putText.call_args_list]
        self.assertIn("No pen detected", labels)
        self.assertEqual(sum(label.startswith("Processing FPS:") for label in labels), 2)
        for call in model.predict.call_args_list:
            self.assertEqual(call.kwargs["device"], "cpu")
        capture.release.assert_called_once()

    def test_quit_keys_release_capture_and_close_windows(self):
        for key in (ord("q"), ord("Q"), 27):
            with self.subTest(key=key):
                cv2 = self.cv2_stub()
                cv2.VideoCapture.return_value.read.return_value = (True, self.frame())
                cv2.waitKey.return_value = key
                model = MagicMock()
                model.predict.return_value = [SimpleNamespace(boxes=[])]
                with patch.dict("sys.modules", {"cv2": cv2}), \
                        patch.object(detect_pen, "load_model", return_value=model):
                    detect_pen.run(detect_pen.parse_args([]))
                self.assertEqual(model.predict.call_count, 1)
                cv2.VideoCapture.return_value.release.assert_called_once()
                cv2.destroyAllWindows.assert_called_once()

    def test_cleanup_on_startup_and_inference_failure(self):
        for stage in ("open", "read", "model", "inference"):
            with self.subTest(stage=stage):
                cv2 = self.cv2_stub()
                capture = cv2.VideoCapture.return_value
                capture.isOpened.return_value = stage != "open"
                capture.read.return_value = (False, None) if stage == "read" else (True, self.frame())
                model = MagicMock()
                model.predict.side_effect = RuntimeError("inference failed")
                with patch.dict("sys.modules", {"cv2": cv2}), \
                        patch.object(detect_pen, "load_model", return_value=model) as load:
                    if stage == "model":
                        load.side_effect = RuntimeError("model failed")
                    with self.assertRaises(RuntimeError):
                        detect_pen.run(detect_pen.parse_args([]))
                capture.release.assert_called_once()
                cv2.destroyAllWindows.assert_called_once()


if __name__ == "__main__":
    unittest.main()
