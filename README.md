# Social Distance Analyzer

Real-time computer-vision application that detects people in images/video and flags pairs whose **image-space distance** falls below a configurable threshold.

> Important: distance is measured in pixels unless the camera is calibrated. It is not a physical-meter measurement by default.

## Features
- YOLO person detection with Ultralytics
- Image and video inference
- Configurable distance threshold
- Visual violation alerts and pair connections
- CSV-style summary output in the CLI
- Reusable distance-analysis module
- Unit tests for core geometry

## Architecture
`Video/Image → YOLO Person Detection → Centroid Extraction → Pairwise Distance Analysis → Violation Overlay`

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py --source path/to/video.mp4 --output outputs/annotated.mp4 --threshold 120
```

For a webcam:
```bash
python app.py --source 0 --threshold 120
```

The first YOLO run downloads the selected model automatically. Use `--model yolov8n.pt` for the lightweight default.

## Test
```bash
pytest -q
```

## Project structure
```text
app.py
social_distance/
  __init__.py
  detector.py
  distance.py
tests/
  test_distance.py
requirements.txt
.gitignore
```

## Limitations
- Pixel distance is perspective-dependent.
- Accurate real-world distance requires camera calibration and a ground-plane transform.
- Detection quality depends on lighting, occlusion, camera angle, and model choice.
- This project is intended for engineering/portfolio demonstration, not safety-critical deployment.

## Technologies
Python · OpenCV · Ultralytics YOLO · NumPy · Pytest
