"""
FastAPI backend for the multi-hazard vision system.

Run with:  uvicorn main:app --reload --port 8000
Then open http://localhost:8000 - it serves the frontend directly.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from config import HAZARD_CLASSES

app = FastAPI(title="Multi-Hazard Vision AI")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

# Models load lazily so the API can boot (and /api/classes can respond) even
# before torch/ultralytics finish importing / downloading weights.
_detector = None
_segmenter = None


def get_detector():
    global _detector
    if _detector is None:
        from detector import HazardDetector
        _detector = HazardDetector()
    return _detector


def get_segmenter():
    global _segmenter
    if _segmenter is None:
        from segmenter import HazardSegmenter
        _segmenter = HazardSegmenter()
    return _segmenter


@app.get("/api/classes")
def list_classes():
    """What the system is configured to look for, and whether it can detect
    each one right now (vs. waiting on fine-tuned weights)."""
    try:
        available = get_detector().available_hazard_keys
    except Exception:
        available = set()
    return [
        {
            "key": hz.key,
            "label": hz.label,
            "severity": hz.severity.value,
            "task": hz.task.value,
            "ready": (not hz.requires_custom_weights) or (hz.key in available) or hz.task.value == "segment",
        }
        for hz in HAZARD_CLASSES.values()
    ]


@app.post("/api/detect")
async def detect(file: UploadFile = File(...)):
    raw = await file.read()
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return JSONResponse({"error": "could not decode image"}, status_code=400)

    t0 = time.time()
    alerts = []

    try:
        for d in get_detector().run(frame):
            alerts.append({
                "id": str(uuid.uuid4()),
                "hazard": d.hazard_key,
                "label": d.label,
                "severity": d.severity,
                "message": d.message,
                "confidence": round(d.confidence, 3),
                "box": [round(v, 1) for v in d.box],
                "shape": "box",
                "ts": time.time(),
            })
    except Exception as e:
        alerts.append(_pipeline_error("detector", e))

    try:
        for s in get_segmenter().run(frame):
            alerts.append({
                "id": str(uuid.uuid4()),
                "hazard": s.hazard_key,
                "label": s.label,
                "severity": s.severity,
                "message": s.message,
                "confidence": round(s.confidence, 3),
                "polygon": _mask_to_polygon(s.mask),
                "shape": "polygon",
                "ts": time.time(),
            })
    except Exception as e:
        alerts.append(_pipeline_error("segmenter", e))

    return {
        "alerts": alerts,
        "frame_size": [frame.shape[1], frame.shape[0]],
        "latency_ms": round((time.time() - t0) * 1000, 1),
    }


def _pipeline_error(stage: str, e: Exception) -> dict:
    return {
        "id": str(uuid.uuid4()), "hazard": "_system", "label": "System",
        "severity": "info", "message": f"{stage} unavailable: {e}",
        "confidence": 0.0, "box": None, "shape": "none", "ts": time.time(),
    }


def _mask_to_polygon(mask: np.ndarray, epsilon: float = 2.0) -> list[list[float]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(largest, epsilon, True)
    return [[float(p[0][0]), float(p[0][1])] for p in approx]


# Serve the frontend (index.html + assets) directly from the API server.
@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR / "index.html")

app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
