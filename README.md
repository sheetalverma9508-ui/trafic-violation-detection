# TrafficGuard AI — AI-Based Traffic Violation Detection System

An intelligent traffic monitoring platform built with **Python, Flask, OpenCV, YOLOv8, EasyOCR, SQLite, Bootstrap 5, and Chart.js** that analyzes uploaded `.mp4` / `.avi` traffic footage or live camera streams and automatically records traffic rule violations with evidence snapshots.

---

## Folder Structure

```text
ai-traffic-violation-detection/
├── backend/
│   ├── __init__.py
│   ├── app.py                # Flask API routes, video upload & live MJPEG stream
│   ├── config.py             # Paths, thresholds & model env configuration
│   └── reports.py            # CSV & JSON violation report generator
├── database/
│   ├── __init__.py
│   ├── db.py                 # SQLite CRUD, search/filter & KPI aggregations
│   └── schema.sql            # violations & detection_runs schema
├── model/
│   ├── __init__.py
│   ├── detector.py           # YOLOv8 vehicle/signal/helmet/triple-riding detector + tracker
│   ├── ocr.py                # OpenCV plate localization + EasyOCR recognition
│   ├── video_processor.py    # Frame annotation, evidence snapshots & background jobs
│   └── weights/
│       └── README.md         # Instructions for YOLOv8, helmet & plate weights
├── frontend/
│   ├── templates/index.html  # Responsive Dark/Light dashboard UI
│   └── static/
│       ├── css/styles.css
│       └── js/dashboard.js   # Chart.js analytics, upload polling & filtering
├── sample_videos/
│   └── generate_sample.py    # Generates a local test MP4 clip
├── tests/
│   ├── test_api.py
│   ├── test_database.py
│   └── test_detector.py
├── uploads/                  # Uploaded & annotated videos
├── evidence/                 # Saved JPEG violation snapshots
├── requirements.txt
└── run.py
```

---

## Installation & Setup

### 1. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

> **Note:** Installing `ultralytics` and `easyocr` downloads PyTorch (~500 MB–2 GB depending on CPU/CUDA).

### 2. Configure AI Models
1. **YOLOv8 Vehicle, Person & Traffic Light Detection (`yolov8n.pt`):**
   - Automatically downloads on first run when `ultralytics` is installed, or place `yolov8n.pt` manually in `model/weights/yolov8n.pt` (or set `YOLO_MODEL_PATH`).
2. **Helmet Detection (`helmet_yolov8.pt` — required to confirm Helmet Violations):**
   - Standard COCO `yolov8n.pt` cannot classify `helmet` vs `no_helmet`. Place a helmet-trained YOLOv8 `.pt` model at `model/weights/helmet_yolov8.pt` (or set `HELMET_MODEL_PATH`).
   - If unavailable, the dashboard clearly indicates Helmet Detection requires `helmet_yolov8.pt` instead of producing false violations.
3. **License Plate Recognition (`EasyOCR`):**
   - Installed via `requirements.txt`. Optionally place a plate-trained YOLOv8 model at `model/weights/license_plate.pt` (`PLATE_MODEL_PATH`) for higher localization precision; otherwise OpenCV morphological contour localization is used automatically.

---

## Running the Application

```bash
python run.py
```
Open **`http://127.0.0.1:5000`** in your browser.

---

## Where to Get Test Traffic Videos
- **Free real traffic & dashcam MP4 clips:** Search **Pexels Videos** or **Pixabay Videos** for *"indian traffic motorcycle"*, *"traffic intersection red light"*, or *"highway traffic cctv"*, and download in MP4 format.
- **Quick pipeline check:** Run `python sample_videos/generate_sample.py` to generate `sample_videos/sample_traffic_scene.mp4` for testing uploads, overlays, and UI flow (real YOLO detection requires real-world traffic footage).

---

## Running Tests

```bash
pytest -v
```
