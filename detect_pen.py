"""Detect a text-prompted pen with YOLOE Small on a webcam or video (CPU)."""

import argparse
from pathlib import Path
import sys
from time import perf_counter


WEIGHTS = "yoloe-11s-seg.pt"
WINDOW = "YOLOE pen detector - Q / Escape to quit"
WEBCAM_WIDTH = 1280
WEBCAM_HEIGHT = 720


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, metavar="INDEX",
                        help="webcam index (default: %(default)s)")
    source.add_argument("--video", type=Path, metavar="PATH",
                        help="read a recorded video instead of a webcam")
    parser.add_argument("--prompt", default="ballpoint pen",
                        help='one text description (default: "ballpoint pen")')
    parser.add_argument("--conf", type=float, default=0.25,
                        help="confidence threshold from 0 to 1 (default: 0.25)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="inference image size; multiples of 32 recommended (default: 640)")
    parser.add_argument("--no-display", action="store_true",
                        help="process a video to EOF without opening a window")
    args = parser.parse_args(argv)
    args.prompt = args.prompt.strip()
    if not args.prompt:
        parser.error("--prompt must contain a non-empty description")
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    if args.imgsz <= 0:
        parser.error("--imgsz must be positive")
    if args.camera < 0:
        parser.error("--camera must be a non-negative index")
    if args.no_display and args.video is None:
        parser.error("--no-display requires --video (so processing ends at EOF)")
    return args


def load_model(prompt):
    try:
        from ultralytics import YOLOE
    except ImportError as exc:
        raise RuntimeError(
            "Cannot import Ultralytics. Activate your virtual environment and run "
            "python -m pip install -r requirements.txt. "
            f"Details: {exc}"
        ) from exc

    print(f"Loading {WEIGHTS} on CPU; configuring prompt: {prompt!r}", flush=True)
    try:
        model = YOLOE(WEIGHTS)
        model.to("cpu")
        # The documented API computes the text embeddings here, once at startup.
        model.set_classes([prompt])
        return model
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {WEIGHTS} or configure the text prompt. "
            "First use requires internet access for the model, MobileCLIP text "
            "encoder and tokenizer. Check your connection and write permission "
            "in this directory. If a download was interrupted, remove the damaged "
            "weights file and retry. See README.md for setup. "
            f"Details: {exc}"
        ) from exc


def draw_detections(cv2, frame, result, prompt):
    """Annotate only this frame's boxes; the dot is the box centre, not the tip."""
    boxes = result.boxes
    count = 0 if boxes is None else len(boxes)
    if not count:
        cv2.putText(frame, "No pen detected", (12, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)
        return 0

    height, width = frame.shape[:2]
    for xyxy, confidence in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist()):
        x1, y1, x2, y2 = xyxy
        centre = (round((x1 + x2) / 2), round((y1 + y2) / 2))
        top_left = (max(0, round(x1)), max(0, round(y1)))
        bottom_right = (min(width - 1, round(x2)), min(height - 1, round(y2)))
        cv2.rectangle(frame, top_left, bottom_right, (0, 220, 0), 2)
        cv2.circle(frame, centre, 4, (0, 0, 255), -1)
        cv2.putText(frame, f"{prompt} {confidence:.2f}",
                    (top_left[0], max(20, top_left[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2, cv2.LINE_AA)
    return count


def run(args):
    if args.video is not None and not args.video.is_file():
        raise RuntimeError(f"Video file does not exist: {args.video}. Check --video PATH.")
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Cannot import OpenCV. Run python -m pip install -r requirements.txt "
            "in your activated virtual environment. "
            f"Details: {exc}"
        ) from exc

    capture = None
    frames = detection_frames = detections = 0
    processing_seconds = 0.0
    try:
        source = str(args.video) if args.video is not None else args.camera
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            if args.video is not None:
                raise RuntimeError(
                    f"Cannot open video: {args.video}. Check that it is readable "
                    "and uses a codec supported by OpenCV; try an MP4 or AVI file."
                )
            raise RuntimeError(
                f"Cannot open webcam {args.camera}. Close other camera apps, "
                "enable Windows Settings > Privacy & security > Camera > "
                f"Let desktop apps access your camera, or try --camera {int(args.camera == 0)}."
            )

        if args.video is None:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, WEBCAM_WIDTH)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM_HEIGHT)

        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError(
                f"Opened {source!r}, but could not read its first frame. "
                "For a webcam, check permissions and close other camera apps. "
                "For a video, check that the file is non-empty and playable."
            )

        height, width = frame.shape[:2]
        if args.video is None:
            print(f"Webcam {args.camera} delivered {width}x{height} "
                  f"(requested {WEBCAM_WIDTH}x{WEBCAM_HEIGHT}).", flush=True)
        model = load_model(args.prompt)
        if not args.no_display:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            if args.video is None:
                scale = min(WEBCAM_WIDTH / width, WEBCAM_HEIGHT / height)
                cv2.resizeWindow(WINDOW, round(width * scale), round(height * scale))
            print("Press Q or Escape to quit (focus the video window).", flush=True)

        while ok and frame is not None:
            started = perf_counter()
            result = model.predict(source=frame, device="cpu", conf=args.conf,
                                   imgsz=args.imgsz, verbose=False)[0]
            # OpenCV supplies a fresh frame each time; never carry boxes forward.
            count = draw_detections(cv2, frame, result, args.prompt)
            elapsed = perf_counter() - started
            processing_seconds += elapsed
            frames += 1
            detections += count
            detection_frames += bool(count)
            cv2.putText(frame, f"Processing FPS: {1 / max(elapsed, 1e-9):.1f}",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
            if not args.no_display:
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            ok, frame = capture.read()
            if not ok or frame is None:
                if args.video is None:
                    raise RuntimeError(
                        "Webcam stopped returning frames. Check its connection, "
                        "permissions and whether another app has taken the camera."
                    )
                print("End of video (or decoder stopped returning frames).")
    except cv2.error as exc:
        raise RuntimeError(
            "OpenCV could not capture, draw or display a frame. Check the input "
            "and install opencv-python with desktop GUI support (not headless). "
            "For a video-only check, try --no-display. "
            f"Details: {exc}"
        ) from exc
    finally:
        if capture is not None:
            capture.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    average_fps = frames / max(processing_seconds, 1e-9)
    print(f"Processed {frames} frames; {detection_frames} frames with detections; "
          f"{detections} boxes; average processing FPS: {average_fps:.1f}.")


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
