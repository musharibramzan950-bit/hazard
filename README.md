# Hazard Vision — Multi-Hazard Monitoring System

A CCTV/webcam pipeline that watches a video feed for ten hazard types — fire,
smoke, blood, fallen person, car crash, weapons, flood water, missing helmet,
missing seatbelt, and structural cracks — and surfaces them as live alerts in
a monitoring dashboard.

## Architecture

```
 webcam / CCTV frame
        │
        ▼
 ┌───────────────────┐     ┌────────────────────────┐
 │   HazardDetector    │     │    HazardSegmenter        │
 │  (YOLO, bounding    │     │  (SAM2, pixel masks for   │
 │   boxes)            │     │   diffuse regions)         │
 │                      │     │                            │
 │  stock COCO model    │     │  heuristic seed proposer  │
 │  → person, car       │     │  → SAM2 mask refinement   │
 │  → heuristics:        │     │  → flood_water,           │
 │    fallen_person,      │     │    building_crack          │
 │    car_crash            │     │                            │
 │                      │     │                            │
 │  optional fine-tuned │     └────────────────────────┘
 │  hazard model        │
 │  → fire, smoke,       │
 │    blood, weapon,     │
 │    no_helmet,          │
 │    no_seatbelt          │
 └───────────────────┘
        │
        ▼
   FastAPI /api/detect  →  JSON alerts  →  dashboard (boxes/masks + log)
```

Two model families do different jobs on purpose:
- **YOLO (detector.py)** for anything that's a discrete object with a clean
  bounding box — fire, weapons, a person, a helmet.
- **SAM2 (segmenter.py)** for anything that's a diffuse region rather than an
  object — flood water and cracks don't have a natural "box", they have a
  shape, so we get a real mask instead of a crude rectangle.

### What works out of the box vs. what needs training

| Hazard | Status | Why |
|---|---|---|
| Fallen person | ✅ works now | derived from stock "person" detections via a lying-down aspect-ratio heuristic |
| Car crash | ✅ works now | derived from stock "car/truck/bus" detections via bounding-box overlap |
| Flood water | ⚠️ heuristic demo | color/position heuristic proposes a seed, SAM2 refines the mask — works reasonably outdoors, will misfire on e.g. wet dark floors |
| Structural crack | ⚠️ heuristic demo | edge-detection proposes a seed, SAM2 refines the mask — same caveat, will pick up any thin dark line |
| Fire, smoke, blood, weapon, no_helmet, no_seatbelt | ❌ needs fine-tuning | not in any pretrained checkpoint — no model on earth detects "blood" without being trained on labeled examples of it |

This is the honest state of a project like this on day one. Faking the last
row would mean the demo silently lies about what it can see, which is a bad
look for exactly the kind of system (safety alerts) where being wrong is
costly.

## Getting it running

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Open **http://localhost:8000** — it serves the dashboard directly. Click
**Start Camera** or **Upload Image**. The Hazard Board on the right shows
which of the 10 classes are `ready` vs `no model` right now.

On first run, `ultralytics` will auto-download `yolo11n.pt` and `sam2_b.pt`
(a few hundred MB total).

## Fine-tuning the missing six classes

1. **Source labeled data.** Roboflow Universe has open datasets for most of
   these individually (fire/smoke, weapons, PPE/helmet detection, seatbelt
   compliance). You'll likely need to merge several single-class datasets
   into one multi-class one, since no single public dataset covers all six.
2. **Combine into one YOLO dataset** with class names exactly matching the
   `key` values in `backend/config.py` (`fire`, `smoke`, `blood`, `weapon`,
   `no_helmet`, `no_seatbelt`).
3. **Train:**
   ```python
   from ultralytics import YOLO
   model = YOLO("yolo11n.pt")  # or yolo26n.pt
   model.train(data="hazards.yaml", epochs=100, imgsz=640)
   ```
4. **Point the app at it** — set `custom_hazard_weights` in
   `backend/config.py` to your trained `.pt` file. The Hazard Board will
   flip those rows from `no model` to `ready` automatically.

## On the model choices in the brief

- **YOLOv12**: it exists (`pip install git+https://github.com/sunsmarterjie/yolov12`),
  but Ultralytics' own docs now describe it as maintained mainly for research
  benchmarking, and recommend YOLO11 or the newer YOLO26 for production —
  YOLO12's attention blocks bring training instability and slower CPU
  inference. This project defaults to `yolo11n.pt` for that reason;
  swap `detector_weights` in `config.py` if you specifically want YOLOv12
  for the resume-line.
- **RT-DETR**: not wired in yet, but it's a straight swap — `from ultralytics
  import RTDETR` has the same `.predict()`/`.track()` interface as `YOLO`,
  so it can drop into `detector.py` as an alternate/ensemble detector.
- **SAM2**: used via `from ultralytics import SAM` in `segmenter.py` — no
  separate repo needed, it's built into the `ultralytics` package.

## Project layout

```
backend/
  config.py      hazard classes, severities, model settings — start here
  detector.py     YOLO bounding-box detection + fallen/crash heuristics
  segmenter.py    SAM2 region segmentation for water/cracks
  main.py          FastAPI app, wires it all together
  requirements.txt
frontend/
  index.html       dashboard: live feed, hazard board, alert log (vanilla JS, no build step)
```
