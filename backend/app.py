"""Flask Backend API & Live MJPEG Camera Server for Traffic Violation Detection."""

from datetime import datetime
import os
import pathlib
import socket
import threading
import time
import uuid

import cv2
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from backend.config import (
    ALLOWED_VIDEO_EXTENSIONS,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_STOP_LINE_Y_PCT,
    EVIDENCE_DIR,
    HELMET_MODEL_PATH,
    MAX_CONTENT_LENGTH,
    PLATE_MODEL_PATH,
    STATIC_DIR,
    TEMPLATE_DIR,
    UPLOAD_DIR,
    YOLO_MODEL_PATH,
)
from backend.reports import build_csv_report, build_json_report
from database.db import (
    clear_all_violations,
    delete_violation,
    get_dashboard_stats,
    init_db,
    insert_violation,
    list_violations,
    record_detection_run,
)
from model.detector import SimpleCentroidTracker, TrafficViolationDetector
from model.ocr import LicensePlateRecognizer
from model.video_processor import VideoProcessingManager, draw_frame_overlay


class LiveCameraStreamManager:
    """Manages an optional live OpenCV webcam / RTSP stream with violation detection."""

    def __init__(
        self,
        detector: TrafficViolationDetector,
        ocr: LicensePlateRecognizer,
        db_path: pathlib.Path | None = None,
    ):
        self.detector = detector
        self.ocr = ocr
        self.db_path = db_path
        self.active = False
        self.cap = None
        self.last_error = ""
        self.stop_line_y_pct = DEFAULT_STOP_LINE_Y_PCT
        self.enable_helmet = True
        self.enable_triple = True
        self.enable_red_light = True
        self._lock = threading.Lock()
        self.tracker = SimpleCentroidTracker()
        self.recent_plates: dict[int, str] = {}
        self.violations_logged = 0

    def start(
        self,
        source: str | int = 0,
        *,
        stop_line_y_pct: float = DEFAULT_STOP_LINE_Y_PCT,
        enable_helmet: bool = True,
        enable_triple: bool = True,
        enable_red_light: bool = True,
    ) -> tuple[bool, str]:
        with self._lock:
            self.stop_internal()
            if not self.detector.yolo_model:
                return False, self.detector.yolo_error or "YOLO model is unavailable."

            cam_src: str | int = int(source) if str(source).isdigit() else str(source)
            cap = cv2.VideoCapture(cam_src)
            if not cap.isOpened():
                self.last_error = f"Unable to open camera source ({cam_src}). Connect a webcam or pass an RTSP URL."
                return False, self.last_error

            self.cap = cap
            self.active = True
            self.last_error = ""
            self.stop_line_y_pct = stop_line_y_pct
            self.enable_helmet = enable_helmet
            self.enable_triple = enable_triple
            self.enable_red_light = enable_red_light
            self.tracker = SimpleCentroidTracker()
            self.recent_plates = {}
            self.violations_logged = 0
            return True, "Live camera monitoring started."

    def stop_internal(self) -> None:
        self.active = False
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    def stop(self) -> None:
        with self._lock:
            vehicles = self.tracker.total_unique_vehicles
            viols = self.violations_logged
            self.stop_internal()
            if vehicles > 0 or viols > 0:
                record_detection_run(
                    run_id=f"cam_{uuid.uuid4().hex[:8]}",
                    source_name="Live Camera",
                    source_type="camera",
                    total_vehicles_detected=vehicles,
                    total_violations_detected=viols,
                    frames_processed=0,
                    status="completed",
                    db_path=self.db_path,
                )

    def frame_generator(self):
        while self.active and self.cap is not None:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue

            try:
                det_result = self.detector.detect_frame(
                    frame,
                    self.tracker,
                    stop_line_y_pct=self.stop_line_y_pct,
                    enable_helmet=self.enable_helmet,
                    enable_triple=self.enable_triple,
                    enable_red_light=self.enable_red_light,
                )
                for v in det_result["violations"]:
                    ocr_res = self.ocr.recognize(frame, v.vehicle_bbox)
                    self.recent_plates[v.track_id] = ocr_res.plate_text
                    annotated_ev = draw_frame_overlay(frame, det_result, self.recent_plates)
                    ev_filename = f"cam_violation_{uuid.uuid4().hex[:10]}.jpg"
                    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(EVIDENCE_DIR / ev_filename), annotated_ev)
                    now = datetime.now()
                    insert_violation(
                        vehicle_number=ocr_res.plate_text,
                        violation_type=v.violation_type,
                        evidence_image=ev_filename,
                        detection_confidence=v.confidence,
                        date_str=now.strftime("%Y-%m-%d"),
                        time_str=now.strftime("%H:%M:%S"),
                        source_video="Live Camera",
                        db_path=self.db_path,
                    )
                    self.violations_logged += 1

                annotated = draw_frame_overlay(frame, det_result, self.recent_plates)
            except Exception as exc:
                self.last_error = str(exc)
                annotated = frame

            ret, buf = cv2.imencode(".jpg", annotated)
            if not ret:
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"


def create_app(
    *,
    detector: TrafficViolationDetector | None = None,
    ocr: LicensePlateRecognizer | None = None,
    db_path: pathlib.Path | None = None,
) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder=str(TEMPLATE_DIR),
        static_folder=str(STATIC_DIR),
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    init_db(db_path)

    det = detector or TrafficViolationDetector(
        yolo_model_path=YOLO_MODEL_PATH,
        helmet_model_path=HELMET_MODEL_PATH,
        conf_threshold=DEFAULT_CONF_THRESHOLD,
    )
    plate_ocr = ocr or LicensePlateRecognizer(plate_model_path=PLATE_MODEL_PATH)
    job_manager = VideoProcessingManager(det, plate_ocr, db_path=db_path)
    cam_manager = LiveCameraStreamManager(det, plate_ocr, db_path=db_path)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"ok": True, "service": "ai-traffic-violation-detection"})

    @app.get("/api/server-info")
    def server_info():
        port = int(os.environ.get("PORT", "5000"))
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("8.8.8.8", 80))
                lan_ip = s.getsockname()[0]
        except Exception:
            lan_ip = "127.0.0.1"
        return jsonify(
            {
                "ok": True,
                "local_url": f"http://127.0.0.1:{port}",
                "lan_url": f"http://{lan_ip}:{port}",
            }
        )

    @app.get("/api/model-status")
    def model_status():
        return jsonify(
            {
                "ok": True,
                "detector": det.get_model_status(),
                "ocr": plate_ocr.get_status(),
                "camera_active": cam_manager.active,
            }
        )

    @app.get("/api/dashboard")
    def dashboard():
        stats = get_dashboard_stats(db_path)
        recent = list_violations(limit=12, db_path=db_path)
        return jsonify({"ok": True, "stats": stats, "recent_violations": recent})

    @app.get("/api/violations")
    def api_list_violations():
        search = request.args.get("search", "")
        vtype = request.args.get("type", "")
        date_f = request.args.get("date", "")
        limit = request.args.get("limit", "200")
        try:
            lim = max(1, min(1000, int(limit)))
        except ValueError:
            lim = 200
        rows = list_violations(search=search, violation_type=vtype, date_filter=date_f, limit=lim, db_path=db_path)
        return jsonify({"ok": True, "violations": rows})

    @app.delete("/api/violations/<int:violation_id>")
    def api_delete_violation(violation_id: int):
        deleted = delete_violation(violation_id, db_path=db_path)
        if not deleted:
            return jsonify({"ok": False, "error": "Violation record not found."}), 404
        return jsonify({"ok": True})

    @app.post("/api/violations/clear")
    def api_clear_violations():
        clear_all_violations(db_path=db_path)
        return jsonify({"ok": True})

    @app.post("/api/upload")
    def api_upload_video():
        if det.yolo_model is None:
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": det.yolo_error
                        or "YOLO model weights are unavailable. Install ultralytics and configure yolov8n.pt.",
                    }
                ),
                503,
            )

        if "video" not in request.files:
            return jsonify({"ok": False, "error": "No video file provided in form field 'video'."}), 400

        file = request.files["video"]
        if not file or not file.filename:
            return jsonify({"ok": False, "error": "Please select an MP4 or AVI video file."}), 400

        clean_name = secure_filename(file.filename)
        ext = pathlib.Path(clean_name).suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            return (
                jsonify({"ok": False, "error": f"Unsupported file format '{ext}'. Upload .mp4 or .avi files only."}),
                400,
            )

        saved_name = f"{uuid.uuid4().hex[:8]}_{clean_name}"
        saved_path = UPLOAD_DIR / saved_name
        file.save(str(saved_path))

        try:
            stop_pct = float(request.form.get("stop_line_y_pct", DEFAULT_STOP_LINE_Y_PCT))
        except ValueError:
            stop_pct = DEFAULT_STOP_LINE_Y_PCT

        enable_helmet = request.form.get("enable_helmet", "true").lower() == "true"
        enable_triple = request.form.get("enable_triple", "true").lower() == "true"
        enable_red_light = request.form.get("enable_red_light", "true").lower() == "true"

        job_id = job_manager.start_video_job(
            saved_path,
            source_name=clean_name,
            stop_line_y_pct=stop_pct,
            enable_helmet=enable_helmet,
            enable_triple=enable_triple,
            enable_red_light=enable_red_light,
        )
        return jsonify({"ok": True, "job_id": job_id, "source_name": clean_name}), 202

    @app.get("/api/jobs/<job_id>")
    def api_job_status(job_id: str):
        job = job_manager.get_job(job_id)
        if not job:
            return jsonify({"ok": False, "error": "Processing job not found."}), 404
        return jsonify({"ok": True, "job": job})

    @app.post("/api/camera/start")
    def api_camera_start():
        data = request.get_json(silent=True) or {}
        source = data.get("source", 0)
        stop_pct = float(data.get("stop_line_y_pct", DEFAULT_STOP_LINE_Y_PCT))
        ok, msg = cam_manager.start(
            source,
            stop_line_y_pct=stop_pct,
            enable_helmet=bool(data.get("enable_helmet", True)),
            enable_triple=bool(data.get("enable_triple", True)),
            enable_red_light=bool(data.get("enable_red_light", True)),
        )
        if not ok:
            return jsonify({"ok": False, "error": msg}), 400
        return jsonify({"ok": True, "message": msg})

    @app.post("/api/camera/stop")
    def api_camera_stop():
        cam_manager.stop()
        return jsonify({"ok": True, "message": "Live camera monitoring stopped."})

    @app.get("/api/camera/feed")
    def api_camera_feed():
        if not cam_manager.active:
            return jsonify({"ok": False, "error": "Live camera is not running."}), 404
        return Response(
            cam_manager.frame_generator(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/api/reports/csv")
    def api_report_csv():
        csv_text = build_csv_report(
            search=request.args.get("search", ""),
            violation_type=request.args.get("type", ""),
            date_filter=request.args.get("date", ""),
            db_path=db_path,
        )
        return Response(
            csv_text,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=traffic_violations_report.csv"},
        )

    @app.get("/api/reports/json")
    def api_report_json():
        json_text = build_json_report(
            search=request.args.get("search", ""),
            violation_type=request.args.get("type", ""),
            date_filter=request.args.get("date", ""),
            db_path=db_path,
        )
        return Response(
            json_text,
            mimetype="application/json",
            headers={"Content-Disposition": "attachment; filename=traffic_violations_report.json"},
        )

    @app.get("/evidence/<path:filename>")
    def serve_evidence(filename: str):
        return send_from_directory(str(EVIDENCE_DIR), filename)

    @app.get("/uploads/<path:filename>")
    def serve_upload(filename: str):
        return send_from_directory(str(UPLOAD_DIR), filename, conditional=True)

    return app
