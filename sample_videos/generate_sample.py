"""Generate a synthetic test traffic MP4/AVI clip for pipeline & UI testing.

Note: Synthetic drawn rectangles are great for checking video upload, frame
processing, and stop-line overlays, while real YOLO detection requires actual
traffic CCTV or dashcam footage (see README.md for free test video sources).
"""

import pathlib

import cv2
import numpy as np


def generate_test_video(output_path: pathlib.Path, width: int = 960, height: int = 540, frames: int = 90) -> pathlib.Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, 15.0, (width, height))

    stop_y = int(height * 0.65)
    for i in range(frames):
        frame = np.full((height, width, 3), (38, 42, 48), dtype=np.uint8)
        # Road markings
        cv2.rectangle(frame, (120, 0), (width - 120, height), (55, 60, 66), -1)
        for dy in range(0, height, 60):
            cv2.rectangle(frame, (width // 2 - 4, dy), (width // 2 + 4, dy + 30), (220, 220, 220), -1)
        cv2.line(frame, (120, stop_y), (width - 120, stop_y), (240, 240, 240), 4)

        # Traffic signal pole (RED)
        cv2.rectangle(frame, (width - 105, 50), (width - 65, 160), (25, 25, 25), -1)
        cv2.circle(frame, (width - 85, 75), 11, (35, 40, 255), -1)
        cv2.circle(frame, (width - 85, 105), 10, (40, 40, 40), -1)
        cv2.circle(frame, (width - 85, 135), 10, (40, 40, 40), -1)

        # Moving vehicle silhouette crossing stop line
        car_y = 120 + i * 4
        cv2.rectangle(frame, (260, car_y), (390, car_y + 90), (200, 120, 60), -1)
        cv2.putText(frame, "DL01AB1234", (275, car_y + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        writer.write(frame)

    writer.release()
    return output_path


if __name__ == "__main__":
    out = pathlib.Path(__file__).resolve().parent / "sample_traffic_scene.mp4"
    generate_test_video(out)
    print("Generated:", out)
