from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from social_distance.detector import annotate_frame, detect_people


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect people and flag close pairs in video/webcam input.")
    parser.add_argument("--source", default="0", help="Video path, image path, or webcam index (default: 0).")
    parser.add_argument("--output", default="outputs/annotated.mp4", help="Output video path for file input.")
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics YOLO model/weights path.")
    parser.add_argument("--threshold", type=float, default=120.0, help="Minimum image-space distance in pixels.")
    parser.add_argument("--confidence", type=float, default=0.35, help="Person detection confidence threshold.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Unable to open source: {args.source}")

    is_webcam = isinstance(source, int)
    writer = None
    if not is_webcam:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    total_frames = total_violations = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            detections = detect_people(model, frame, args.confidence)
            frame, violations = annotate_frame(frame, detections, args.threshold)
            total_frames += 1
            total_violations += violations
            if writer:
                writer.write(frame)
            if is_webcam:
                cv2.imshow("Social Distance Analyzer", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    print(f"Processed frames: {total_frames}")
    print(f"Detected violation-pairs across frames: {total_violations}")
    if writer:
        print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
