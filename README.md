# Webcam pen detector

A small CPU-only Python experiment using pretrained Ultralytics YOLOE Small
(`yoloe-11s-seg.pt`) and the single text prompt `ballpoint pen`. It draws boxes,
confidence scores and red box-centre dots. The dot is not the pen tip. This version
does detection only; it has no tracking, trajectory prediction or custom training.
Pretrained detection quality, especially for a thin pen hidden by a hand, must be
evaluated on your own scenes.

## Windows PowerShell setup

Install 64-bit Python 3.11 or 3.12 and Git for Windows (the tokenizer dependency
can be installed from GitHub). From this project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python detect_pen.py
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of
`python` in the commands after creating the environment. No GPU or CUDA is needed;
the script explicitly selects `cpu`.

The first run needs internet and a writable working directory. Ultralytics downloads
the YOLOE weights, and configuring the text prompt downloads `mobileclip_blt.ts`
(the text encoder) and may install the Ultralytics CLIP tokenizer from GitHub.
Allow time for these downloads and the first inference to finish. Keep the files
in the working directory and launch from the same directory to reuse them.
The model and prompt are configured once per process, before the frame loop.
See the [official YOLOE documentation](https://docs.ultralytics.com/models/yoloe/)
and [YOLOE Python API](https://docs.ultralytics.com/reference/models/yolo/model/#ultralytics.models.yolo.model.YOLOE.set_classes).

## Run

```powershell
python detect_pen.py
python detect_pen.py --camera 1 --conf 0.15 --imgsz 640
python detect_pen.py --prompt "felt-tip marker" --conf 0.20 --imgsz 480
python detect_pen.py --video ".\clips\pen-test.mp4"
python detect_pen.py --video ".\clips\pen-test.mp4" --no-display
```

`--camera` and `--video` are mutually exclusive; the default is webcam 0. Focus
the video window and press **Q** or **Escape** to quit. Closing the window or
pressing Ctrl+C also releases the capture. Videos stop at EOF (or a decode failure).
`--no-display` processes a video to completion and prints a frame/detection summary.

The webcam requests 1280 × 720. At startup, the terminal shows the resolution
the camera actually delivers. The preview opens at up to 1280 × 720 and preserves
the frame's aspect ratio. Use `--imgsz 960` to try more detail during detection
if your CPU can handle the extra work.

`--conf` defaults to 0.25: lowering it can recover missed pens but add false
positives. `--imgsz` defaults to 640: smaller sizes usually run faster but may miss
thin or distant pens; try multiples of 32 such as 320, 480 and 640. OpenCV input
frames are resized by YOLOE for inference; boxes are returned in original frame
coordinates. Segmentation masks are not displayed.

Processing FPS is measured with a wall-clock timer around each prediction
(including preprocessing and postprocessing) plus box annotation. It excludes
capture, display, keyboard waiting and startup downloads/prompt encoding. The first
prediction includes warmup and can be much slower. Recorded video runs as fast as
processing allows, rather than pacing playback to its original FPS.

If the camera cannot open, close Teams/Zoom/other camera apps, check Windows
**Settings > Privacy & security > Camera > Let desktop apps access your camera**,
and try another index such as `--camera 1`. If a video cannot open, verify the path and that the clip
plays normally; try an MP4 or AVI with a different codec. For model errors, check
internet access and write permissions, install the requirements in the active
environment, and remove a partially downloaded weights file before retrying.

## Quick manual check

Use consistent lighting and start with `--conf 0.25 --imgsz 640`:

1. **Empty desk:** run for about 10 seconds. Expect `No pen detected`, no boxes or
   centre dots, and a changing FPS reading. Note any false positives.
2. **Stationary pen:** place a visible pen on the desk for about 10 seconds.
   Check that the label, confidence, box and centre dot match it. Remove the pen:
   any boxes must disappear on the next processed frame.
3. **Pen moving in your hand:** hold it still, rotate it, move it across the frame,
   then partly hide it with your fingers. Note missed frames, flicker, false boxes
   on your hand and FPS. Confirm Q or Escape exits, then restart to confirm the
   camera was released. Repeat with a different prompt or threshold to compare.

Record these scenes in a clip for repeatable comparisons with `--video`. A blank
synthetic video checks input and the no-detection path, but cannot establish real
pen accuracy or consistency while moving and rotating.
