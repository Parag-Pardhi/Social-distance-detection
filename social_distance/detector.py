from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO

from .distance import find_violations


@dataclass(frozen=True)
class Detection:
    box: tuple[int, int, int, int]
    confidence: float
    center: tuple[float, float]


def detect_people(model: YOLO, frame: Any, confidence: float = 0.35) -> list[Detection]:
    """Detect class 0 (person) and return bounding boxes plus centroids."""
    result = model.predict(frame, conf=confidence, classes=[0], verbose=False)[0]
    detections: list[Detection] = []
    if result.boxes is None:
        return detections
    for box, conf in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()):
        x1, y1, x2, y2 = map(int, box)
        detections.append(Detection((x1, y1, x2, y2), float(conf), ((x1 + x2) / 2, (y1 + y2) / 2)))
    return detections


def annotate_frame(frame: Any, detections: list[Detection], threshold: float) -> tuple[Any, int]:
    """Draw detections and distance violations on a frame."""
    centers = [d.center for d in detections]
    violations = find_violations(centers, threshold)
    violating_ids = {i for pair in violations for i in pair[:2]}

    for index, detection in enumerate(detections):
        x1, y1, x2, y2 = detection.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255) if index in violating_ids else (0, 200, 0), 2)
        cv2.putText(frame, f"Person {index + 1} {detection.confidence:.2f}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    for i, j, distance in violations:
        p1 = tuple(map(int, centers[i]))
        p2 = tuple(map(int, centers[j]))
        cv2.line(frame, p1, p2, (0, 0, 255), 2)
        midpoint = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        cv2.putText(frame, f"{distance:.0f}px", midpoint, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    cv2.putText(frame, f"People: {len(detections)} | Violations: {len(violations)}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame, len(violations)
