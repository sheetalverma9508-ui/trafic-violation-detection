"""Video Annotation, Evidence Capture & Background Job Processing."""

from datetime import datetime
import pathlib
import threading
import time
from typing import Any
import uuid

import cv2
import numpy as np

from backend.config import EVIDENCE_DIR, FRAME_STRIDE, UPLOAD_DIR
from database.db import insert_violation, record_detection_run
from model.detector import SimpleCentroidTracker, TrafficViolationDetector
from model.ocr import LicensePlateRecognizer


def draw_frame_overlay(frame: np.ndarray, det_result: dict[str, Any], recent_plates: dict[int, str]) -> np.ndarray:
    """Render bounding boxes, stop line, signal badge, and violation alerts on a frame."""
    out = frame.copy()
    h, w = out.shape[:2]
    stop_y = int(det_result["stop_line_y"])
    signal_state = det_result["signal_state"]

    # Draw Stop Line
    line_color = (45, 55, 255) if signal_state == "RED" else (0, 215, 130)
    cv2.line(out, (0, stop_y), (w, stop_y), line_color, 2)
    cv2.putText(
        out,
        f"STOP LINE | SIGNAL: {signal_state}",
        (16, max(28, stop_y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        line_color,
        2,
        cv2.LINE_AA,
    )

    # Traffic lights
    for tl in det_result["traffic_lights"]:
        x1, y1, x2, y2 = tl.bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 215, 255), 2)
        cv2.putText(out, f"Signal ({signal_state})", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 215, 255), 2)

    # Helmet detections
    for hb in det_result.get("helmet_boxes", []):
        x1, y1, x2, y2 = hb.bbox
        is_no = "no" in hb.label.lower() or "without" in hb.label.lower()
        col = (36, 48, 255) if is_no else (60, 220, 120)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        cv2.putText(out, f"{hb.label} {hb.confidence:.0%}", (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1)

    # Tracked vehicles
    violating_ids = {v.track_id: v for v in det_result["violations"]}
    for tr in det_result["tracked_vehicles"]:
        x1, y1, x2, y2 = tr.bbox
        has_viol = tr.track_id in violating_ids or bool(tr.logged_types)
        color = (40, 48, 255) if has_viol else (46, 204, 113)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3 if has_viol else 2)

        plate = recent_plates.get(tr.track_id, "")
        tag = f"#{tr.track_id} {tr.label} {tr.confidence:.0%}"
        if plate and plate != "UNREADABLE":
            tag += f" [{plate}]"
        if tr.track_id in violating_ids:
            tag = f"VIOLATION: {violating_ids[tr.track_id].violation_type}" + (f" [{plate}]" if plate else "")

        cv2.rectangle(out, (x1, max(0, y1 - 24)), (min(w, x1 + max(180, len(tag) * 9)), y1), color, -1)
        cv2.putText(out, tag, (x1 + 4, max(16, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return out


class VideoProcessingManager:
    """Manages asynchronous video violation analysis jobs and evidence snapshots."""

    def __init__(
        self,
        detector: TrafficViolationDetector,
        ocr: LicensePlateRecognizer,
        db_path: pathlib.Path | None = None,
    ):
        self.detector = detector
        self.ocr = ocr
        self.db_path = db_path
        self.jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self.jobs.get(job_id)
            return dict(job) if job else None

    def _update_job(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            if job_id in self.jobs:
                self.jobs[job_id].update(fields)

    def start_video_job(
        self,
        video_path: pathlib.Path,
        *,
        source_name: str,
        stop_line_y_pct: float = 0.65,
        enable_helmet: bool = True,
        enable_triple: bool = True,
        enable_red_light: bool = True,
        frame_stride: int = FRAME_STRIDE,
    ) -> str:
        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            self.jobs[job_id] = {
                "job_id": job_id,
                "source_name": source_name,
                "status": "queued",
                "progress": 0,
                "frames_processed": 0,
                "total_frames": 0,
                "total_vehicles_detected": 0,
                "total_violations_detected": 0,
                "recent_violations": [],
                "annotated_video_url": "",
                "preview_image_url": "",
                "error": "",
            }

        thread = threading.Thread(
            target=self._run_job,
            args=(job_id, video_path, source_name, stop_line_y_pct, enable_helmet, enable_triple, enable_red_light, frame_stride),
            daemon=True,
        )
        thread.start()
        return job_id

    def _run_job(
        self,
        job_id: str,
        video_path: pathlib.Path,
        source_name: str,
        stop_line_y_pct: float,
        enable_helmet: bool,
        enable_triple: bool,
        enable_red_light: bool,
        frame_stride: int,
    ) -> None:
        self._update_job(job_id, status="processing")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            self._update_job(job_id, status="failed", error="Could not open uploaded video file.")
            return

        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)

            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

            annotated_name = f"annotated_{job_id}.mp4"
            annotated_path = UPLOAD_DIR / annotated_name
            out_fps = max(1.0, fps / max(1, frame_stride))
            writer = cv2.VideoWriter(str(annotated_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (width, height))

            tracker = SimpleCentroidTracker()
            recent_plates: dict[int, str] = {}
            found_violations: list[dict[str, Any]] = []
            frame_idx = 0
            processed_count = 0

            self._update_job(job_id, total_frames=total_frames)

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if frame_stride > 1 and (frame_idx % frame_stride != 0):
                    continue

                processed_count += 1
                det_result = self.detector.detect_frame(
                    frame,
                    tracker,
                    stop_line_y_pct=stop_line_y_pct,
                    enable_helmet=enable_helmet,
                    enable_triple=enable_triple,
                    enable_red_light=enable_red_light,
                )

                for v in det_result["violations"]:
                    ocr_res = self.ocr.recognize(frame, v.vehicle_bbox)
                    recent_plates[v.track_id] = ocr_res.plate_text

                    annotated_ev = draw_frame_overlay(frame, det_result, recent_plates)
                    ev_filename = f"violation_{job_id}_{len(found_violations) + 1}_{uuid.uuid4().hex[:6]}.jpg"
                    ev_path = EVIDENCE_DIR / ev_filename
                    cv2.imwrite(str(ev_path), annotated_ev)

                    now = datetime.now()
                    vid = insert_violation(
                        vehicle_number=ocr_res.plate_text,
                        violation_type=v.violation_type,
                        evidence_image=ev_filename,
                        detection_confidence=v.confidence,
                        date_str=now.strftime("%Y-%m-%d"),
                        time_str=now.strftime("%H:%M:%S"),
                        source_video=source_name,
                        db_path=self.db_path,
                    )
                    found_violations.append(
                        {
                            "violation_id": vid,
                            "vehicle_number": ocr_res.plate_text,
                            "violation_type": v.violation_type,
                            "date": now.strftime("%Y-%m-%d"),
                            "time": now.strftime("%H:%M:%S"),
                            "evidence_image": ev_filename,
                            "detection_confidence": round(v.confidence, 4),
                        }
                    )

                annotated_frame = draw_frame_overlay(frame, det_result, recent_plates)
                writer.write(annotated_frame)

                preview_name = f"preview_{job_id}.jpg"
                if processed_count == 1 or processed_count % 3 == 0:
                    cv2.imwrite(str(UPLOAD_DIR / preview_name), annotated_frame)

                pct = int(min(99, (frame_idx / total_frames) * 100)) if total_frames > 0 else 50
                self._update_job(
                    job_id,
                    progress=pct,
                    frames_processed=processed_count,
                    total_vehicles_detected=det_result["total_unique_vehicles"],
                    total_violations_detected=len(found_violations),
                    recent_violations=found_violations[-10:],
                    preview_image_url=f"/uploads/{preview_name}",
                )

            writer.release()

            record_detection_run(
                run_id=job_id,
                source_name=source_name,
                source_type="video",
                total_vehicles_detected=tracker.total_unique_vehicles,
                total_violations_detected=len(found_violations),
                frames_processed=processed_count,
                status="completed",
                annotated_video=annotated_name,
                db_path=self.db_path,
            )

            self._update_job(
                job_id,
                status="completed",
                progress=100,
                frames_processed=processed_count,
                total_vehicles_detected=tracker.total_unique_vehicles,
                total_violations_detected=len(found_violations),
                recent_violations=found_violations,
                annotated_video_url=f"/uploads/{annotated_name}",
            )
        except Exception as exc:
            self._update_job(job_id, status="failed", error=str(exc))
            record_detection_run(
                run_id=job_id,
                source_name=source_name,
                source_type="video",
                total_vehicles_detected=0,
                total_violations_detected=0,
                frames_processed=0,
                status="failed",
                db_path=self.db_path,
            )
        finally:
            cap.release()
