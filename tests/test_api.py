"""Integration tests for Flask API, error handling, CSV/JSON reports & video job pipeline."""

import io
import time

import numpy as np

from backend.app import create_app
from model.detector import COCO_MOTORCYCLE, COCO_PERSON, DetectionBox, TrafficViolationDetector
from model.ocr import LicensePlateRecognizer, PlateOCRResult
from sample_videos.generate_sample import generate_test_video


class StubBox:
    def __init__(self, cls_id, conf, xyxy):
        self.cls = [cls_id]
        self.conf = [conf]
        self.xyxy = [np.array(xyxy, dtype=float)]


class StubResult:
    def __init__(self, boxes):
        self.boxes = boxes


class StubYOLO:
    def __call__(self, frame, conf=0.35, verbose=False):
        return [
            StubResult(
                [
                    StubBox(COCO_MOTORCYCLE, 0.92, [240, 220, 380, 350]),
                    StubBox(COCO_PERSON, 0.90, [250, 150, 295, 310]),
                    StubBox(COCO_PERSON, 0.89, [295, 155, 340, 315]),
                    StubBox(COCO_PERSON, 0.87, [340, 160, 385, 320]),
                ]
            )
        ]


def test_api_dashboard_reports_and_upload_flow(tmp_path, monkeypatch):
    import backend.app as bapp
    import model.video_processor as vp

    monkeypatch.setattr(vp, "EVIDENCE_DIR", tmp_path / "evidence")
    monkeypatch.setattr(vp, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(bapp, "EVIDENCE_DIR", tmp_path / "evidence")
    monkeypatch.setattr(bapp, "UPLOAD_DIR", tmp_path / "uploads")

    det = TrafficViolationDetector.__new__(TrafficViolationDetector)
    det.conf_threshold = 0.35
    det.yolo_installed = True
    det.yolo_source = "stub"
    det.yolo_error = None
    det.yolo_model = StubYOLO()
    det.helmet_model = None
    det.helmet_model_loaded = False
    det.helmet_no_helmet_classes = set()

    ocr = LicensePlateRecognizer.__new__(LicensePlateRecognizer)
    ocr.reader = object()
    ocr.plate_model = None
    ocr.easyocr_installed = True
    ocr.easyocr_error = None
    ocr.plate_model_loaded = False
    ocr.recognize = lambda frame, bbox: PlateOCRResult(plate_text="DL01AB1234", confidence=0.91)

    app = create_app(detector=det, ocr=ocr, db_path=tmp_path / "traffic.db")
    client = app.test_client()

    assert client.get("/").status_code == 200
    assert client.get("/api/health").get_json()["ok"] is True

    # Invalid upload checks
    assert client.post("/api/upload").status_code == 400
    bad_ext = client.post("/api/upload", data={"video": (io.BytesIO(b"hello"), "notes.txt")})
    assert bad_ext.status_code == 400

    # Real generated MP4 upload & processing
    mp4_path = generate_test_video(tmp_path / "sample.mp4", frames=6)
    with mp4_path.open("rb") as f:
        up_resp = client.post("/api/upload", data={"video": (f, "sample.mp4"), "stop_line_y_pct": "0.65"})
    assert up_resp.status_code == 202
    job_id = up_resp.get_json()["job_id"]

    job = None
    for _ in range(40):
        jr = client.get(f"/api/jobs/{job_id}").get_json()
        job = jr["job"]
        if job["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)

    assert job is not None and job["status"] == "completed", job
    assert job["total_violations_detected"] >= 1

    dash = client.get("/api/dashboard").get_json()
    assert dash["stats"]["triple_riding_violations"] >= 1
    assert dash["stats"]["total_vehicles_detected"] >= 1

    csv_resp = client.get("/api/reports/csv")
    assert csv_resp.status_code == 200
    assert "DL01AB1234" in csv_resp.get_data(as_text=True)


def test_upload_rejected_cleanly_when_yolo_unavailable(tmp_path):
    det = TrafficViolationDetector.__new__(TrafficViolationDetector)
    det.conf_threshold = 0.35
    det.yolo_installed = False
    det.yolo_source = "yolov8n.pt"
    det.yolo_error = "Ultralytics YOLO package is not installed."
    det.yolo_model = None
    det.helmet_model = None
    det.helmet_model_loaded = False
    det.helmet_no_helmet_classes = set()

    ocr = LicensePlateRecognizer.__new__(LicensePlateRecognizer)
    ocr.reader = None
    ocr.plate_model = None
    ocr.easyocr_installed = False
    ocr.easyocr_error = "EasyOCR not installed"
    ocr.plate_model_loaded = False

    app = create_app(detector=det, ocr=ocr, db_path=tmp_path / "no_yolo.db")
    client = app.test_client()

    status_resp = client.get("/api/model-status").get_json()
    assert status_resp["detector"]["yolo_ready"] is False
    assert status_resp["detector"]["helmet_model_loaded"] is False

    resp = client.post("/api/upload", data={"video": (io.BytesIO(b"123"), "clip.mp4")})
    assert resp.status_code == 503
    assert "YOLO" in resp.get_json()["error"]
