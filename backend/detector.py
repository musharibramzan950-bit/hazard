"""
Bounding-box detection layer.

Two models can be active at once:
  - a stock pretrained model (COCO) -> gives us "person" / "car" for free,
    which the heuristics below turn into "fallen_person" / "car_crash"
  - an optional fine-tuned "hazard" model -> gives us fire/smoke/blood/
    weapon/no_helmet/no_seatbelt once you've trained one (see README)

If no hazard weights are present, those classes simply report as
unavailable instead of silently pretending to detect them.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass

from config import HAZARD_CLASSES, MODEL_CONFIG, COCO_BACKED_CLASSES, Severity, TaskType

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover - surfaced clearly at runtime instead
    YOLO = None


@dataclass
class Detection:
    hazard_key: str
    label: str
    severity: str
    message: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 (pixels)


class HazardDetector:
    def __init__(self, config=MODEL_CONFIG):
        if YOLO is None:
            raise RuntimeError(
                "ultralytics is not installed. Run: pip install ultralytics"
            )
        self.config = config
        self.base_model = YOLO(config.detector_weights)
        self.hazard_model = YOLO(config.custom_hazard_weights) if config.custom_hazard_weights else None
        self._track_history: dict[int, tuple[float, float, float]] = {}  # track_id -> (cx, cy, t)

    @property
    def available_hazard_keys(self) -> set[str]:
        """Which of the 10 hazard classes this instance can actually detect right now."""
        available = set(COCO_BACKED_CLASSES) | {"fallen_person", "car_crash"}
        if self.hazard_model is not None:
            available |= set(self.hazard_model.names.values())
        return available

    def run(self, frame) -> list[Detection]:
        detections: list[Detection] = []
        detections += self._run_base_model(frame)
        if self.hazard_model is not None:
            detections += self._run_hazard_model(frame)
        return detections

    # -- stock COCO model: person/car + derived heuristics ------------------
    def _run_base_model(self, frame) -> list[Detection]:
        results = self.base_model.track(
            frame, persist=True, verbose=False, conf=self.config.confidence_threshold
        )[0]
        people, vehicles = [], []

        for box in results.boxes:
            cls_name = self.base_model.names[int(box.cls[0])]
            xyxy = tuple(box.xyxy[0].tolist())
            conf = float(box.conf[0])
            if cls_name == "person":
                people.append((xyxy, conf))
            elif cls_name in {"car", "truck", "bus"}:
                vehicles.append((xyxy, conf))

        out = []
        out += self._detect_fallen(people)
        out += self._detect_crash(vehicles)
        return out

    def _detect_fallen(self, people) -> list[Detection]:
        out = []
        for (x1, y1, x2, y2), conf in people:
            w, h = x2 - x1, y2 - y1
            if h == 0:
                continue
            if (w / h) >= self.config.fallen_aspect_ratio:
                hz = HAZARD_CLASSES["fallen_person"]
                out.append(Detection(hz.key, hz.label, hz.severity.value, hz.message, conf, (x1, y1, x2, y2)))
        return out

    def _detect_crash(self, vehicles) -> list[Detection]:
        out = []
        for (a, conf_a), (b, conf_b) in itertools.combinations(vehicles, 2):
            if _iou(a, b) >= self.config.crash_iou_threshold:
                hz = HAZARD_CLASSES["car_crash"]
                merged = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                out.append(Detection(hz.key, hz.label, hz.severity.value, hz.message,
                                      min(conf_a, conf_b), merged))
        return out

    # -- fine-tuned hazard model (fire/smoke/blood/weapon/helmet/seatbelt) --
    def _run_hazard_model(self, frame) -> list[Detection]:
        results = self.hazard_model.predict(frame, verbose=False, conf=self.config.confidence_threshold)[0]
        out = []
        for box in results.boxes:
            cls_name = self.hazard_model.names[int(box.cls[0])]
            hz = HAZARD_CLASSES.get(cls_name)
            if hz is None or hz.task != TaskType.DETECT:
                continue
            xyxy = tuple(box.xyxy[0].tolist())
            conf = float(box.conf[0])
            out.append(Detection(hz.key, hz.label, hz.severity.value, hz.message, conf, xyxy))
        return out


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)
