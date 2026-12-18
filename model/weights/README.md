# AI Model Weights Directory

Place or configure your YOLO `.pt` weights here:

1. **General Vehicle, Person & Traffic Light Model (Required for YOLO detection):**
   - Path: `model/weights/yolov8n.pt` (or set `YOLO_MODEL_PATH`)
   - Auto-downloads automatically when `ultralytics` runs `YOLO("yolov8n.pt")` with internet access, or download manually from Ultralytics releases and save as `model/weights/yolov8n.pt`.

2. **Helmet Detection Model (Required to confirm Helmet Violations):**
   - Path: `model/weights/helmet_yolov8.pt` (or set `HELMET_MODEL_PATH`)
   - Standard COCO `yolov8n.pt` does **not** include `helmet` / `no_helmet` classes. To enable automatic Helmet Violation confirmation, train or download a YOLOv8 helmet model (classes containing `helmet` and `no_helmet` / `without_helmet`) and place it at `model/weights/helmet_yolov8.pt`.
   - When `helmet_yolov8.pt` is absent, the system safely disables helmet-violation confirmation rather than producing false/fake detections.

3. **Dedicated License Plate Detector (Optional — improves EasyOCR accuracy):**
   - Path: `model/weights/license_plate.pt` (or set `PLATE_MODEL_PATH`)
   - When absent, `model/ocr.py` uses OpenCV contour-based plate region localization inside the violating vehicle crop before running EasyOCR.
