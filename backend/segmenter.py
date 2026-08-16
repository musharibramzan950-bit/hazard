"""
Segmentation layer for the two hazards that are regions, not objects:
flood water and structural cracks. SAM2 is a *promptable* segmenter, not a
classifier - it can turn a point/box into a precise mask, but it doesn't know
what "flood water" means on its own.

The honest architecture (and what's implemented here) is:
  1. A cheap heuristic proposes *candidate seed points* (e.g. "this patch of
     pixels looks like standing water").
  2. SAM2 turns that seed into a precise mask so you get real area/shape,
     not just a crude heuristic box.

For production accuracy, swap step 1 for a small fine-tuned YOLO-seg or
classifier trained on a flood/crack dataset (Roboflow Universe has both) -
that's a drop-in replacement for `_propose_water_seeds` / `_propose_crack_seeds`.
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass

from config import HAZARD_CLASSES, MODEL_CONFIG

try:
    from ultralytics import SAM
except ImportError:  # pragma: no cover
    SAM = None


@dataclass
class SegmentResult:
    hazard_key: str
    label: str
    severity: str
    message: str
    confidence: float
    mask: np.ndarray          # boolean HxW mask
    area_fraction: float       # fraction of frame covered


class HazardSegmenter:
    def __init__(self, config=MODEL_CONFIG):
        if SAM is None:
            raise RuntimeError("ultralytics is not installed. Run: pip install ultralytics")
        self.model = SAM(config.segmenter_weights)

    def run(self, frame) -> list[SegmentResult]:
        out = []
        out += self._segment_hazard(frame, "flood_water", self._propose_water_seeds(frame))
        out += self._segment_hazard(frame, "building_crack", self._propose_crack_seeds(frame))
        return out

    def _segment_hazard(self, frame, hazard_key: str, seed_points: list[tuple[int, int]]) -> list[SegmentResult]:
        if not seed_points:
            return []
        hz = HAZARD_CLASSES[hazard_key]
        results = self.model(frame, points=[list(p) for p in seed_points],
                              labels=[1] * len(seed_points), verbose=False)[0]
        if results.masks is None:
            return []

        h, w = frame.shape[:2]
        out = []
        for mask_tensor in results.masks.data:
            mask = mask_tensor.cpu().numpy().astype(bool)
            area_fraction = float(mask.sum()) / (h * w)
            if area_fraction < 0.01:
                continue  # ignore specks - not a meaningful hazard region
            confidence = min(0.95, 0.5 + area_fraction)  # crude proxy; a trained proposer would give a real score
            out.append(SegmentResult(hz.key, hz.label, hz.severity.value, hz.message,
                                      confidence, mask, area_fraction))
        return out

    # -- heuristic seed proposers (replace with a trained model for real use) --
    def _propose_water_seeds(self, frame) -> list[tuple[int, int]]:
        """Flag low-saturation, reflective, horizontally-continuous patches in the lower frame."""
        h, w = frame.shape[:2]
        lower_half = frame[h // 2:, :]
        hsv = cv2.cvtColor(lower_half, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        water_mask = (sat < 60) & (val > 80) & (val < 200)
        ys, xs = np.where(water_mask)
        if len(xs) < (0.05 * lower_half.size / 3):
            return []
        cx, cy = int(xs.mean()), int(ys.mean()) + h // 2
        return [(cx, cy)]

    def _propose_crack_seeds(self, frame) -> list[tuple[int, int]]:
        """Flag thin, elongated, high-contrast contours typical of cracks on a flat surface."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 160)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        seeds = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            length = max(w, h)
            thickness = min(w, h) + 1
            if length > 80 and length / thickness > 6:  # long and thin
                seeds.append((x + w // 2, y + h // 2))
        return seeds[:3]  # cap so one noisy frame doesn't spam SAM calls
