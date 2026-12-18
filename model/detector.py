"""Real YOLO + OpenCV Traffic Object, Signal, Helmet, Triple Riding & Red-Light Violation Detector."""

from dataclasses import dataclass, field
import pathlib
from typing import Any

import cv2
import numpy as np

try:
    from ultralytics import YOLO  # type: ignore
except ImportError:
    YOLO = None


# Standard COCO class IDs used by YOLOv8
COCO_PERSON = 0
COCO_BICYCLE = 1
COCO_CAR = 2
COCO_MOTORCYCLE = 3
COCO_BUS = 5
COCO_TRUCK = 7
COCO_TRAFFIC_LIGHT = 9

VEHICLE_CLASSES = {
    COCO_CAR: "car",
    COCO_MOTORCYCLE: "motorcycle",
    COCO_BUS: "bus",
    COCO_TRUCK: "truck",
}


@dataclass
class DetectionBox:
    label: str
    class_id: int
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, float(y2))


@dataclass
class ConfirmedViolation:
    violation_type: str
    vehicle_bbox: tuple[int, int, int, int]
    confidence: float
    track_id: int
    extra_label: str = ""


@dataclass
class TrackedVehicle:
    track_id: int
    label: str
    bbox: tuple[int, int, int, int]
    confidence: float
    prev_bottom_y: float
    curr_bottom_y: float
    missed_frames: int = 0
    logged_types: set[str] = field(default_factory=set)


class SimpleCentroidTracker:
    """Lightweight IoU + centroid tracker across video frames."""

    def __init__(self, max_distance: float = 90.0, max_missed: int = 12):
        self.next_id = 1
        self.tracks: dict[int, TrackedVehicle] = {}
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.total_unique_vehicles = 0

    def update(self, vehicles: list[DetectionBox]) -> list[TrackedVehicle]:
        unmatched_tracks = set(self.tracks.keys())
        matched: list[TrackedVehicle] = []

        for det in vehicles:
            cx, cy = det.center
            best_tid = None
            best_dist = self.max_distance
            for tid in unmatched_tracks:
                tr = self.tracks[tid]
                tx1, ty1, tx2, ty2 = tr.bbox
                tcx, tcy = (tx1 + tx2) / 2.0, (ty1 + ty2) / 2.0
                dist = float(np.hypot(cx - tcx, cy - tcy))
                if dist < best_dist and (tr.label == det.label or tr.label != "motorcycle"):
                    best_dist = dist
                    best_tid = tid

            if best_tid is not None:
                unmatched_tracks.remove(best_tid)
                tr = self.tracks[best_tid]
                tr.prev_bottom_y = tr.curr_bottom_y
                tr.curr_bottom_y = det.bottom_center[1]
                tr.bbox = det.bbox
                tr.confidence = det.confidence
                tr.missed_frames = 0
                matched.append(tr)
            else:
                tid = self.next_id
                self.next_id += 1
                self.total_unique_vehicles += 1
                by = det.bottom_center[1]
                tr = TrackedVehicle(
                    track_id=tid,
                    label=det.label,
                    bbox=det.bbox,
                    confidence=det.confidence,
                    prev_bottom_y=by,
                    curr_bottom_y=by,
                )
                self.tracks[tid] = tr
                matched.append(tr)

        for tid in list(unmatched_tracks):
            self.tracks[tid].missed_frames += 1
            if self.tracks[tid].missed_frames > self.max_missed:
                del self.tracks[tid]

        return matched


class TrafficViolationDetector:
    """Loads real YOLO weights and evaluates Helmet, Triple Riding & Red Light conditions."""

    def __init__(
        self,
        yolo_model_path: str | pathlib.Path,
        helmet_model_path: str | pathlib.Path | None = None,
        conf_threshold: float = 0.35,
    ):
        self.conf_threshold = float(conf_threshold)
        self.yolo_installed = YOLO is not None
        self.yolo_model = None
        self.yolo_error: str | None = None
        self.yolo_source = str(yolo_model_path)

        self.helmet_model = None
        self.helmet_model_loaded = False
        self.helmet_no_helmet_classes: set[int] = set()

        self._load_models(yolo_model_path, helmet_model_path)

    def _load_models(self, yolo_path: str | pathlib.Path, helmet_path: str | pathlib.Path | None) -> None:
        if YOLO is None:
            self.yolo_error = (
                "Ultralytics YOLO package is not installed. "
                "Run `pip install -r requirements.txt` to enable real AI object detection."
            )
            return

        yp = pathlib.Path(yolo_path)
        try:
            if yp.exists() and yp.is_file():
                self.yolo_model = YOLO(str(yp))
                self.yolo_source = str(yp)
            else:
                # Ultralytics downloads yolov8n.pt automatically if internet is available
                yp.parent.mkdir(parents=True, exist_ok=True)
                self.yolo_model = YOLO("yolov8n.pt")
                self.yolo_source = "yolov8n.pt"
        except Exception as exc:
            self.yolo_error = (
                f"Failed to load YOLO weights ({yp.name}): {exc}. "
                "Download yolov8n.pt into model/weights/yolov8n.pt."
            )
            self.yolo_model = None

        if helmet_path:
            hp = pathlib.Path(helmet_path)
            if hp.exists() and hp.is_file():
                try:
                    self.helmet_model = YOLO(str(hp))
                    names = getattr(self.helmet_model, "names", {}) or {}
                    for cid, cname in names.items():
                        norm = str(cname).lower().replace("-", "_").replace(" ", "_")
                        if "no_helmet" in norm or "without_helmet" in norm or "nohelmet" in norm:
                            self.helmet_no_helmet_classes.add(int(cid))
                    if self.helmet_no_helmet_classes:
                        self.helmet_model_loaded = True
                except Exception:
                    self.helmet_model = None

    def get_model_status(self) -> dict[str, Any]:
        return {
            "yolo_installed": self.yolo_installed,
            "yolo_ready": self.yolo_model is not None,
            "yolo_source": self.yolo_source,
            "yolo_error": self.yolo_error,
            "helmet_model_loaded": self.helmet_model_loaded,
            "helmet_instructions": (
                "Active (helmet_yolov8.pt loaded)"
                if self.helmet_model_loaded
                else "Not loaded. Place a helmet-trained YOLOv8 model at model/weights/helmet_yolov8.pt "
                "(with a 'no_helmet' / 'without_helmet' class) to confirm helmet violations."
            ),
        }

    @staticmethod
    def classify_traffic_light_hsv(crop: np.ndarray) -> str:
        """Determine traffic signal color ('RED', 'GREEN', 'YELLOW', or 'UNKNOWN') from HSV pixels."""
        if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 6:
            return "UNKNOWN"
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        # Red wraps around 0 and 180 in OpenCV HSV
        red1 = cv2.inRange(hsv, np.array([0, 95, 110]), np.array([12, 255, 255]))
        red2 = cv2.inRange(hsv, np.array([165, 95, 110]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(red1, red2)

        green_mask = cv2.inRange(hsv, np.array([38, 70, 90]), np.array([92, 255, 255]))
        yellow_mask = cv2.inRange(hsv, np.array([15, 95, 120]), np.array([35, 255, 255]))

        total = float(crop.shape[0] * crop.shape[1])
        red_ratio = float(np.count_nonzero(red_mask)) / total
        green_ratio = float(np.count_nonzero(green_mask)) / total
        yellow_ratio = float(np.count_nonzero(yellow_mask)) / total

        if red_ratio >= 0.06 and red_ratio > green_ratio * 1.6 and red_ratio > yellow_ratio * 1.4:
            return "RED"
        if green_ratio >= 0.06 and green_ratio > red_ratio * 1.5:
            return "GREEN"
        if yellow_ratio >= 0.06 and yellow_ratio > red_ratio * 1.3:
            return "YELLOW"
        return "UNKNOWN"

    @staticmethod
    def _riders_on_motorcycle(moto_box: tuple[int, int, int, int], persons: list[DetectionBox]) -> list[DetectionBox]:
        """Count distinct detected persons positioned as riders on the given motorcycle box."""
        mx1, my1, mx2, my2 = moto_box
        mw = max(mx2 - mx1, 1)
        mh = max(my2 - my1, 1)
        # Rider zone spans slightly wider than bike width and extends above top of bike
        zone_x1 = mx1 - 0.18 * mw
        zone_x2 = mx2 + 0.18 * mw
        zone_y1 = my1 - 0.75 * mh
        zone_y2 = my2 + 0.08 * mh

        riders = []
        for p in persons:
            px1, py1, px2, py2 = p.bbox
            pcx, pcy = p.center
            inter_x1 = max(mx1 - 0.12 * mw, px1)
            inter_x2 = min(mx2 + 0.12 * mw, px2)
            inter_y1 = max(zone_y1, py1)
            inter_y2 = min(zone_y2, py2)
            if inter_x2 > inter_x1 and inter_y2 > inter_y1:
                if zone_x1 <= pcx <= zone_x2 and zone_y1 <= pcy <= zone_y2:
                    riders.append(p)
        return riders

    def detect_frame(
        self,
        frame: np.ndarray,
        tracker: SimpleCentroidTracker,
        *,
        stop_line_y_pct: float = 0.65,
        signal_roi: tuple[int, int, int, int] | None = None,
        enable_helmet: bool = True,
        enable_triple: bool = True,
        enable_red_light: bool = True,
    ) -> dict[str, Any]:
        """Run YOLO + Helmet + Signal analysis on a single BGR frame."""
        if self.yolo_model is None:
            raise RuntimeError(self.yolo_error or "YOLO model is not loaded.")

        fh, fw = frame.shape[:2]
        stop_line_y = int(fh * max(0.15, min(0.92, stop_line_y_pct)))

        results = self.yolo_model(frame, conf=self.conf_threshold, verbose=False)[0]
        persons: list[DetectionBox] = []
        vehicles: list[DetectionBox] = []
        traffic_lights: list[DetectionBox] = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(fw, x2), min(fh, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            if cls_id == COCO_PERSON:
                persons.append(DetectionBox("person", cls_id, conf, (x1, y1, x2, y2)))
            elif cls_id in VEHICLE_CLASSES:
                vehicles.append(DetectionBox(VEHICLE_CLASSES[cls_id], cls_id, conf, (x1, y1, x2, y2)))
            elif cls_id == COCO_TRAFFIC_LIGHT:
                traffic_lights.append(DetectionBox("traffic light", cls_id, conf, (x1, y1, x2, y2)))

        tracked = tracker.update(vehicles)

        # Determine active traffic signal state from detected traffic light or custom ROI
        signal_state = "UNKNOWN"
        if signal_roi is not None:
            sx1, sy1, sx2, sy2 = signal_roi
            sx1, sy1 = max(0, sx1), max(0, sy1)
            sx2, sy2 = min(fw, sx2), min(fh, sy2)
            if sx2 > sx1 and sy2 > sy1:
                signal_state = self.classify_traffic_light_hsv(frame[sy1:sy2, sx1:sx2])
        elif traffic_lights:
            # Prefer highest-confidence detected traffic light
            best_tl = max(traffic_lights, key=lambda t: t.confidence)
            tx1, ty1, tx2, ty2 = best_tl.bbox
            signal_state = self.classify_traffic_light_hsv(frame[ty1:ty2, tx1:tx2])

        violations: list[ConfirmedViolation] = []
        helmet_boxes: list[DetectionBox] = []

        # 1. Helmet Violation (requires real helmet-trained YOLO weights)
        if enable_helmet and self.helmet_model is not None and self.helmet_model_loaded:
            motorcycles = [tr for tr in tracked if tr.label == "motorcycle"]
            if motorcycles:
                hres = self.helmet_model(frame, conf=self.conf_threshold, verbose=False)[0]
                for hbox in hres.boxes:
                    h_cls = int(hbox.cls[0])
                    h_conf = float(hbox.conf[0])
                    hx1, hy1, hx2, hy2 = [int(v) for v in hbox.xyxy[0].tolist()]
                    h_label = str(self.helmet_model.names.get(h_cls, h_cls))
                    det_h = DetectionBox(h_label, h_cls, h_conf, (hx1, hy1, hx2, hy2))
                    helmet_boxes.append(det_h)

                    if h_cls in self.helmet_no_helmet_classes:
                        hcx, hcy = det_h.center
                        for moto in motorcycles:
                            if "Helmet Violation" in moto.logged_types:
                                continue
                            mx1, my1, mx2, my2 = moto.bbox
                            mw = max(mx2 - mx1, 1)
                            mh = max(my2 - my1, 1)
                            if (mx1 - 0.2 * mw) <= hcx <= (mx2 + 0.2 * mw) and (my1 - 0.85 * mh) <= hcy <= my2:
                                moto.logged_types.add("Helmet Violation")
                                violations.append(
                                    ConfirmedViolation(
                                        violation_type="Helmet Violation",
                                        vehicle_bbox=moto.bbox,
                                        confidence=min(moto.confidence, h_conf),
                                        track_id=moto.track_id,
                                        extra_label="No Helmet",
                                    )
                                )
                                break

        # 2. Triple Riding Detection (>= 3 distinct YOLO person detections on 1 motorcycle)
        if enable_triple:
            for tr in tracked:
                if tr.label != "motorcycle" or "Triple Riding" in tr.logged_types:
                    continue
                riders = self._riders_on_motorcycle(tr.bbox, persons)
                if len(riders) >= 3:
                    tr.logged_types.add("Triple Riding")
                    avg_conf = sum(r.confidence for r in riders) / len(riders)
                    violations.append(
                        ConfirmedViolation(
                            violation_type="Triple Riding",
                            vehicle_bbox=tr.bbox,
                            confidence=min(tr.confidence, avg_conf),
                            track_id=tr.track_id,
                            extra_label=f"{len(riders)} Riders",
                        )
                    )

        # 3. Red Light Violation (confirmed ONLY when signal_state == 'RED' AND vehicle crosses stop line)
        if enable_red_light and signal_state == "RED":
            for tr in tracked:
                if "Red Light Violation" in tr.logged_types:
                    continue
                crossed_down = tr.prev_bottom_y < stop_line_y <= tr.curr_bottom_y
                crossed_up = tr.prev_bottom_y > stop_line_y >= tr.curr_bottom_y
                if crossed_down or crossed_up:
                    tr.logged_types.add("Red Light Violation")
                    violations.append(
                        ConfirmedViolation(
                            violation_type="Red Light Violation",
                            vehicle_bbox=tr.bbox,
                            confidence=tr.confidence,
                            track_id=tr.track_id,
                            extra_label="Signal RED",
                        )
                    )

        return {
            "tracked_vehicles": tracked,
            "persons": persons,
            "traffic_lights": traffic_lights,
            "helmet_boxes": helmet_boxes,
            "signal_state": signal_state,
            "stop_line_y": stop_line_y,
            "violations": violations,
            "total_unique_vehicles": tracker.total_unique_vehicles,
        }
