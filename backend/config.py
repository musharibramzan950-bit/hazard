"""
Central configuration for the multi-hazard vision pipeline.

This is the single place that defines *what* the system looks for and
*how urgently* it should care. Add a new hazard by adding one entry here
and (if it needs a bbox model) making sure your weights file predicts
that class name.
"""

from dataclasses import dataclass, field
from enum import Enum


class Severity(str, Enum):
    CRITICAL = "critical"   # fire, weapon, fallen person, crash, blood -> alert immediately
    WARNING = "warning"     # missing PPE, flood water, cracks -> flag for review
    INFO = "info"           # detected but not inherently dangerous


class TaskType(str, Enum):
    DETECT = "detect"        # bounding-box object detector (YOLO family)
    SEGMENT = "segment"      # pixel-mask model (SAM2/SAM3) - for diffuse/irregular regions
    HEURISTIC = "heuristic"  # derived from a DETECT class using geometry/tracking, not a
                              # class a model predicts directly


@dataclass
class HazardClass:
    key: str                 # internal id, matches model class name where task=DETECT
    label: str                # human-readable label shown in the UI
    severity: Severity
    task: TaskType
    message: str               # shown in the alert feed
    requires_custom_weights: bool = True  # False only for classes covered by stock COCO


# ---------------------------------------------------------------------------
# The 10 hazard classes from the brief.
# ---------------------------------------------------------------------------
HAZARD_CLASSES: dict[str, HazardClass] = {
    "fire": HazardClass(
        key="fire", label="Fire", severity=Severity.CRITICAL, task=TaskType.DETECT,
        message="Fire detected",
    ),
    "smoke": HazardClass(
        key="smoke", label="Smoke", severity=Severity.CRITICAL, task=TaskType.DETECT,
        message="Smoke detected",
    ),
    "blood": HazardClass(
        key="blood", label="Blood", severity=Severity.CRITICAL, task=TaskType.DETECT,
        message="Possible blood / injury detected",
    ),
    "fallen_person": HazardClass(
        key="fallen_person", label="Fallen Person", severity=Severity.CRITICAL,
        task=TaskType.HEURISTIC,
        message="Person may have fallen",
        requires_custom_weights=False,  # derived from the stock "person" class
    ),
    "car_crash": HazardClass(
        key="car_crash", label="Car Crash", severity=Severity.CRITICAL,
        task=TaskType.HEURISTIC,
        message="Possible vehicle collision",
        requires_custom_weights=False,  # derived from stock "car"/"truck" classes
    ),
    "weapon": HazardClass(
        key="weapon", label="Weapon", severity=Severity.CRITICAL, task=TaskType.DETECT,
        message="Weapon detected",
    ),
    "flood_water": HazardClass(
        key="flood_water", label="Flood Water", severity=Severity.WARNING,
        task=TaskType.SEGMENT,
        message="Standing/flood water detected",
    ),
    "no_helmet": HazardClass(
        key="no_helmet", label="No Helmet", severity=Severity.WARNING, task=TaskType.DETECT,
        message="Rider/worker without a helmet",
    ),
    "no_seatbelt": HazardClass(
        key="no_seatbelt", label="No Seatbelt", severity=Severity.WARNING, task=TaskType.DETECT,
        message="Driver/passenger without a seatbelt",
    ),
    "building_crack": HazardClass(
        key="building_crack", label="Structural Crack", severity=Severity.WARNING,
        task=TaskType.SEGMENT,
        message="Crack detected on structure",
    ),
}

# Classes the demo can actually detect out of the box with stock pretrained
# weights (no fine-tuning needed): plain "person" and "car" detection, which
# the heuristics above build on. Everything else needs a fine-tuned checkpoint
# dropped into backend/models/.
COCO_BACKED_CLASSES = {"person", "car", "truck", "bus", "motorcycle"}

# ---------------------------------------------------------------------------
# Model settings
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    # Ultralytics recommends YOLO11/YOLO26 over YOLO12 for anything but
    # research benchmarking (YOLO12's attention blocks are slower on CPU and
    # less stable to train). Swap this if you specifically want YOLOv12.
    detector_weights: str = "yolo11n.pt"          # pretrained fallback (COCO)
    custom_hazard_weights: str | None = None        # e.g. "models/hazards.pt" once fine-tuned
    segmenter_weights: str = "sam2_b.pt"            # SAM2 via ultralytics
    confidence_threshold: float = 0.35
    fallen_aspect_ratio: float = 1.4                # width/height above this => "lying down"
    crash_iou_threshold: float = 0.15               # bbox overlap between two vehicles


MODEL_CONFIG = ModelConfig()
