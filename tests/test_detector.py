"""Unit tests for traffic signal HSV classification, triple riding, red light & OCR filtering."""

import numpy as np

from model.detector import (
    COCO_CAR,
    COCO_MOTORCYCLE,
    COCO_PERSON,
    DetectionBox,
    SimpleCentroidTracker,
    TrafficViolationDetector,
)
from model.ocr import LicensePlateRecognizer


def test_traffic_light_hsv_classification():
    red_img = np.zeros((60, 30, 3), dtype=np.uint8)
    red_img[5:25, 5:25] = (0, 0, 255)  # BGR Red
    assert TrafficViolationDetector.classify_traffic_light_hsv(red_img) == "RED"

    green_img = np.zeros((60, 30, 3), dtype=np.uint8)
    green_img[35:55, 5:25] = (0, 255, 0)  # BGR Green
    assert TrafficViolationDetector.classify_traffic_light_hsv(green_img) == "GREEN"


def test_triple_riding_condition_requires_three_riders():
    moto = (100, 200, 220, 320)
    two_persons = [
        DetectionBox("person", COCO_PERSON, 0.9, (110, 140, 155, 290)),
        DetectionBox("person", COCO_PERSON, 0.88, (155, 145, 205, 295)),
    ]
    assert len(TrafficViolationDetector._riders_on_motorcycle(moto, two_persons)) == 2

    three_persons = two_persons + [
        DetectionBox("person", COCO_PERSON, 0.85, (185, 150, 225, 295)),
    ]
    assert len(TrafficViolationDetector._riders_on_motorcycle(moto, three_persons)) == 3


def test_red_light_crossing_only_on_red_signal():
    class FakeBox:
        def __init__(self, cls_id, conf, xyxy):
            self.cls = [cls_id]
            self.conf = [conf]
            self.xyxy = [np.array(xyxy, dtype=float)]

    class FakeResult:
        def __init__(self, boxes):
            self.boxes = boxes

    det = TrafficViolationDetector.__new__(TrafficViolationDetector)
    det.conf_threshold = 0.35
    det.helmet_model = None
    det.helmet_model_loaded = False
    det.helmet_no_helmet_classes = set()

    tracker = SimpleCentroidTracker()
    # Frame 1: car above stop line (65% of 400 = 260), red traffic light at top-right
    frame1 = np.zeros((400, 600, 3), dtype=np.uint8)
    frame1[20:60, 500:530] = (0, 0, 255)  # Red signal crop

    # Inject deterministic YOLO return for frame 1 & frame 2
    seq = iter(
        [
            [FakeResult([FakeBox(COCO_CAR, 0.91, [200, 180, 300, 250]), FakeBox(9, 0.90, [500, 20, 530, 60])])],
            [FakeResult([FakeBox(COCO_CAR, 0.92, [200, 205, 300, 275]), FakeBox(9, 0.90, [500, 20, 530, 60])])],
        ]
    )
    det.yolo_model = lambda frame, conf=0.35, verbose=False: next(seq)

    res1 = det.detect_frame(frame1, tracker, stop_line_y_pct=0.65)
    assert res1["signal_state"] == "RED"
    assert res1["violations"] == []

    res2 = det.detect_frame(frame1, tracker, stop_line_y_pct=0.65)
    assert len(res2["violations"]) == 1
    assert res2["violations"][0].violation_type == "Red Light Violation"


def test_plate_text_validation():
    assert LicensePlateRecognizer._clean_plate_text("dl-01 ab 1234") == "DL01AB1234"
    assert LicensePlateRecognizer._clean_plate_text("ONLYTEXT") == ""
    assert LicensePlateRecognizer._clean_plate_text("AB") == ""


def test_helmet_violation_only_confirmed_with_helmet_model():
    class FakeBox:
        def __init__(self, cls_id, conf, xyxy):
            self.cls = [cls_id]
            self.conf = [conf]
            self.xyxy = [np.array(xyxy, dtype=float)]

    class FakeResult:
        def __init__(self, boxes):
            self.boxes = boxes

    det = TrafficViolationDetector.__new__(TrafficViolationDetector)
    det.conf_threshold = 0.35
    det.yolo_model = lambda frame, conf=0.35, verbose=False: [
        FakeResult([FakeBox(COCO_MOTORCYCLE, 0.9, [100, 180, 220, 320])])
    ]
    det.helmet_model = None
    det.helmet_model_loaded = False
    det.helmet_no_helmet_classes = set()

    frame = np.zeros((400, 500, 3), dtype=np.uint8)
    res_no_model = det.detect_frame(frame, SimpleCentroidTracker())
    assert res_no_model["violations"] == []

    det.helmet_model_loaded = True
    det.helmet_no_helmet_classes = {1}
    det.helmet_model = lambda frame, conf=0.35, verbose=False: [
        FakeResult([FakeBox(1, 0.88, [130, 110, 185, 165])])
    ]
    det.helmet_model.names = {0: "helmet", 1: "no_helmet"}
    res_with_model = det.detect_frame(frame, SimpleCentroidTracker())
    assert len(res_with_model["violations"]) == 1
    assert res_with_model["violations"][0].violation_type == "Helmet Violation"
