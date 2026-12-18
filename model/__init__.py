"""AI Detection, OCR & Video Processing package."""

from model.detector import SimpleCentroidTracker, TrafficViolationDetector
from model.ocr import LicensePlateRecognizer
from model.video_processor import VideoProcessingManager, draw_frame_overlay

__all__ = [
    "LicensePlateRecognizer",
    "SimpleCentroidTracker",
    "TrafficViolationDetector",
    "VideoProcessingManager",
    "draw_frame_overlay",
]
