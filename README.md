# Social Distance Analyzer

![CI](https://github.com/Parag-Pardhi/Social-distance-detection/actions/workflows/ci.yml/badge.svg) ![Python](https://img.shields.io/badge/python-3.11-blue)

A command-line tool that finds people in an image, video or webcam feed with YOLO, and highlights pairs who are closer together than a distance you set.

Distance is measured in **pixels**, not metres. Real distances would need a calibrated camera.

## How it works

```mermaid
flowchart LR
    A[Image, video or webcam] --> B[YOLO person detection]
    B --> C[Centre of each person]
    C --> D[Distance between every pair]
    D --> E[Close pairs drawn in red]
```

The distance logic is separate from the detector, in `social_distance/distance.py`, so it can be tested without a model or a video.

## Quick start

```bash
git clone https://github.com/Parag-Pardhi/Social-distance-detection.git
cd Social-distance-detection
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python app.py --source path/to/video.mp4 --output outputs/annotated.mp4
python app.py --source 0        # webcam, press q to quit
```

The YOLO model is downloaded on the first run. The tool saves an annotated video and prints how many frames and close pairs it found.

| Option | Default | Meaning |
|---|---|---|
| `--source` | `0` | Video path, image path or webcam number |
| `--output` | `outputs/annotated.mp4` | Where to save the annotated video |
| `--threshold` | `120` | Minimum distance in pixels |
| `--confidence` | `0.35` | Minimum confidence for a detected person |
| `--model` | `yolov8n.pt` | YOLO model or weights file |

## Testing

```bash
pytest -q
```

The tests cover the distance calculation, the threshold and input validation. CI runs them on every push. Detection accuracy has not been measured.

## Limitations

- Two people can look close in the image while standing far apart, because pixel distance ignores depth. A ground-plane transform would fix this.
- The count is of close pairs per frame, so the same pair is counted again in every frame.
- Results depend on lighting, camera angle, people blocking each other and the model used.
- This is a learning project and is not suitable for safety decisions.

## Built with

Python, OpenCV, Ultralytics YOLO, NumPy, Pytest
