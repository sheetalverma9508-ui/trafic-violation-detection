"""Application configuration and directory paths."""

import os
import pathlib

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent

FRONTEND_DIR = BASE_DIR / "frontend"
TEMPLATE_DIR = FRONTEND_DIR / "templates"
STATIC_DIR = FRONTEND_DIR / "static"

DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = pathlib.Path(os.environ.get("TRAFFIC_DB_PATH", str(DATABASE_DIR / "traffic.db")))
SCHEMA_PATH = DATABASE_DIR / "schema.sql"

UPLOAD_DIR = BASE_DIR / "uploads"
EVIDENCE_DIR = BASE_DIR / "evidence"
SAMPLE_VIDEOS_DIR = BASE_DIR / "sample_videos"
MODEL_DIR = BASE_DIR / "model"
WEIGHTS_DIR = MODEL_DIR / "weights"

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi"}
MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500 MB

# AI Model Paths (configurable via environment variables)
YOLO_MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", str(WEIGHTS_DIR / "yolov8n.pt"))
HELMET_MODEL_PATH = os.environ.get("HELMET_MODEL_PATH", str(WEIGHTS_DIR / "helmet_yolov8.pt"))
PLATE_MODEL_PATH = os.environ.get("PLATE_MODEL_PATH", str(WEIGHTS_DIR / "license_plate.pt"))

DEFAULT_CONF_THRESHOLD = float(os.environ.get("DETECTION_CONF", "0.35"))
DEFAULT_STOP_LINE_Y_PCT = float(os.environ.get("STOP_LINE_Y_PCT", "0.65"))
FRAME_STRIDE = int(os.environ.get("FRAME_STRIDE", "2"))
