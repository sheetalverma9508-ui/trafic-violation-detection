"""License Plate Localization and OCR using OpenCV + EasyOCR."""

from dataclasses import dataclass
import pathlib
import re
from typing import Any

import cv2
import numpy as np

try:
    import easyocr  # type: ignore
except ImportError:
    easyocr = None

try:
    from ultralytics import YOLO  # type: ignore
except ImportError:
    YOLO = None


@dataclass
class PlateOCRResult:
    plate_text: str
    confidence: float
    plate_bbox: tuple[int, int, int, int] | None = None


class LicensePlateRecognizer:
    """Extracts vehicle registration numbers from violating vehicle crops."""

    def __init__(self, plate_model_path: str | pathlib.Path | None = None, use_gpu: bool = False):
        self.reader = None
        self.plate_model = None
        self.easyocr_installed = easyocr is not None
        self.easyocr_error: str | None = None
        self.plate_model_loaded = False

        if easyocr is not None:
            try:
                self.reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
            except Exception as exc:
                self.easyocr_error = str(exc)
                self.reader = None

        if YOLO is not None and plate_model_path:
            p = pathlib.Path(plate_model_path)
            if p.exists() and p.is_file():
                try:
                    self.plate_model = YOLO(str(p))
                    self.plate_model_loaded = True
                except Exception:
                    self.plate_model = None

    def get_status(self) -> dict[str, Any]:
        return {
            "easyocr_installed": self.easyocr_installed,
            "easyocr_ready": self.reader is not None,
            "easyocr_error": self.easyocr_error,
            "plate_model_loaded": self.plate_model_loaded,
        }

    @staticmethod
    def _clean_plate_text(raw_text: str) -> str:
        cleaned = re.sub(r"[^A-Z0-9]", "", (raw_text or "").upper())
        # Require plausible registration format (>= 4 chars with letters + digits)
        if len(cleaned) < 4 or len(cleaned) > 12:
            return ""
        has_alpha = any(c.isalpha() for c in cleaned)
        has_digit = any(c.isdigit() for c in cleaned)
        if not (has_alpha and has_digit):
            return ""
        return cleaned

    @staticmethod
    def _preprocess_crop(crop: np.ndarray) -> np.ndarray:
        if crop.size == 0:
            return crop
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        if w < 180:
            scale = max(2.0, 220.0 / max(w, 1))
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        filtered = cv2.bilateralFilter(enhanced, 9, 75, 75)
        return filtered

    def _find_plate_candidates(self, vehicle_crop: np.ndarray) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
        """Locate rectangular number-plate candidate regions via YOLO or OpenCV contours."""
        h, w = vehicle_crop.shape[:2]
        if h < 20 or w < 20:
            return []

        if self.plate_model is not None:
            try:
                res = self.plate_model(vehicle_crop, conf=0.25, verbose=False)[0]
                boxes = []
                for box in res.boxes:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    if x2 > x1 + 10 and y2 > y1 + 8:
                        boxes.append((vehicle_crop[y1:y2, x1:x2], (x1, y1, x2, y2)))
                if boxes:
                    return boxes
            except Exception:
                pass

        # OpenCV edge + rectangular contour localization in lower 65% of vehicle
        y_start = int(h * 0.35)
        roi = vehicle_crop[y_start:h, 0:w]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.bilateralFilter(gray, 11, 17, 17)
        edges = cv2.Canny(blur, 30, 180)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[tuple[float, np.ndarray, tuple[int, int, int, int]]] = []
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw < 30 or ch < 12:
                continue
            aspect = cw / float(ch)
            area_ratio = (cw * ch) / float(max(w * h, 1))
            if 1.8 <= aspect <= 6.2 and 0.006 <= area_ratio <= 0.35:
                ay1 = y_start + y
                ay2 = y_start + y + ch
                candidates.append((cw * ch, vehicle_crop[ay1:ay2, x : x + cw], (x, ay1, x + cw, ay2)))

        candidates.sort(key=lambda item: item[0], reverse=True)
        result = [(crop, box) for _, crop, box in candidates[:3]]
        # Always include lower-center fallback region for OCR
        result.append((roi, (0, y_start, w, h)))
        return result

    def recognize(self, frame: np.ndarray, vehicle_bbox: tuple[int, int, int, int]) -> PlateOCRResult:
        """Run EasyOCR on candidate license-plate crops within vehicle_bbox."""
        if self.reader is None:
            return PlateOCRResult(plate_text="UNREADABLE", confidence=0.0, plate_bbox=None)

        fh, fw = frame.shape[:2]
        vx1, vy1, vx2, vy2 = [int(v) for v in vehicle_bbox]
        vx1, vy1 = max(0, vx1), max(0, vy1)
        vx2, vy2 = min(fw, vx2), min(fh, vy2)
        if vx2 <= vx1 + 16 or vy2 <= vy1 + 16:
            return PlateOCRResult(plate_text="UNREADABLE", confidence=0.0, plate_bbox=None)

        vehicle_crop = frame[vy1:vy2, vx1:vx2]
        candidates = self._find_plate_candidates(vehicle_crop)

        best_text = ""
        best_conf = 0.0
        best_box = None

        for crop, (cx1, cy1, cx2, cy2) in candidates:
            proc = self._preprocess_crop(crop)
            if proc.size == 0:
                continue
            try:
                ocr_results = self.reader.readtext(
                    proc,
                    allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
                    detail=1,
                )
            except Exception:
                continue

            combined_parts = []
            confs = []
            for _, text, conf in ocr_results:
                cleaned_part = re.sub(r"[^A-Z0-9]", "", (text or "").upper())
                if cleaned_part:
                    combined_parts.append(cleaned_part)
                    confs.append(float(conf))

            if not combined_parts:
                continue

            candidate_text = self._clean_plate_text("".join(combined_parts))
            avg_conf = sum(confs) / len(confs) if confs else 0.0
            if candidate_text and avg_conf > best_conf:
                best_text = candidate_text
                best_conf = avg_conf
                best_box = (vx1 + cx1, vy1 + cy1, vx1 + cx2, vy1 + cy2)

        if not best_text:
            return PlateOCRResult(plate_text="UNREADABLE", confidence=0.0, plate_bbox=None)

        return PlateOCRResult(plate_text=best_text, confidence=round(best_conf, 4), plate_bbox=best_box)
