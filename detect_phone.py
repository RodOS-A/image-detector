"""
Phone detector using YOLOv8 pre-trained on COCO (no custom training needed).
Draws a bounding box around any cell phone visible in the webcam feed.

Usage:
  python detect_phone.py [--source 0] [--conf 0.4]

Controls:
  Q → quit
"""
import argparse
import time
import cv2
import numpy as np
from ultralytics import YOLO

# YOLOv8n pre-trained on COCO — downloads automatically on first run (~6 MB)
MODEL_NAME   = "yolov8n.pt"
COCO_PHONE   = "cell phone"   # class name in COCO dataset

GRID_STEP    = 80
GRID_ALPHA   = 0.20
BOX_COLOR    = (0, 200, 255)   # orange-ish
LABEL_COLOR  = (255, 255, 255)

# Approximate real width of a phone in cm (used for distance estimate)
PHONE_WIDTH_CM = 7.5


def estimate_focal(frame_w: int, fov_deg: float = 62.0) -> float:
    return (frame_w / 2) / np.tan(np.radians(fov_deg / 2))


def real_distance(bbox_w_px: float, focal_px: float) -> float:
    if bbox_w_px <= 0:
        return 0.0
    return (PHONE_WIDTH_CM * focal_px) / bbox_w_px


def draw_grid(frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    for x in range(0, w, GRID_STEP):
        cv2.line(overlay, (x, 0), (x, h), (100, 100, 100), 1)
    for y in range(0, h, GRID_STEP):
        cv2.line(overlay, (0, y), (w, y), (100, 100, 100), 1)
    cv2.addWeighted(overlay, GRID_ALPHA, frame, 1 - GRID_ALPHA, 0, frame)


def draw_phone_box(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    conf: float,
    dist_cm: float,
    cx_px: float,
    cy_px: float,
) -> None:
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]

    # Bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)

    # Corner accents for a cleaner look
    corner = 12
    for (sx, sy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1),
                              (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(frame, (sx, sy), (sx + dx * corner, sy), BOX_COLOR, 3)
        cv2.line(frame, (sx, sy), (sx, sy + dy * corner), BOX_COLOR, 3)

    # Label: confidence + distance
    label = f"PHONE  {conf:.0%}  ~{dist_cm:.0f} cm"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), BOX_COLOR, -1)
    cv2.putText(frame, label, (x1 + 3, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # Crosshair at bbox center
    cx, cy = int(cx_px), int(cy_px)
    cv2.drawMarker(frame, (cx, cy), BOX_COLOR, cv2.MARKER_CROSS, 16, 2)

    # Position readout
    pos_label = f"px ({cx_px:.0f}, {cy_px:.0f})"
    cv2.putText(frame, pos_label, (cx + 10, cy - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, BOX_COLOR, 1)


def run(source: int | str, conf_threshold: float):
    model = YOLO(MODEL_NAME)
    cap   = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Cannot open source: {source}")
        return

    ret, first = cap.read()
    if not ret:
        print("Cannot read frame.")
        return
    H, W = first.shape[:2]
    focal = estimate_focal(W)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=conf_threshold, classes=None, verbose=False)[0]

        draw_grid(frame)

        phone_count = 0
        for box in results.boxes:
            class_name = model.names[int(box.cls)]
            if class_name != COCO_PHONE:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cx_px = (x1 + x2) / 2
            cy_px = (y1 + y2) / 2
            bw    = x2 - x1
            dist  = real_distance(bw, focal)
            conf  = float(box.conf)

            draw_phone_box(frame, (x1, y1, x2, y2), conf, dist, cx_px, cy_px)
            phone_count += 1

        # FPS + phone count
        fps = 1.0 / max(time.time() - prev_time, 1e-6)
        prev_time = time.time()
        status = f"FPS {fps:.1f}   phones: {phone_count}"
        cv2.putText(frame, status, (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 220), 2)

        cv2.imshow("Phone Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=0, help="Camera index or video path")
    parser.add_argument("--conf",   type=float, default=0.4, help="Confidence threshold")
    args   = parser.parse_args()
    source = int(args.source) if str(args.source).isdigit() else args.source
    run(source, args.conf)
