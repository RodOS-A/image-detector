"""
Object detector using YOLOv8 pre-trained on COCO (no training needed).
Detects everyday objects from your webcam in mirror mode.

Controls (in camera window):
  ← / →   : previous / next object
  0-9      : jump to object by index shown in menu
  Q        : quit
"""
import argparse
import time
import cv2
import numpy as np
from ultralytics import YOLO

MODEL_NAME = "yolov8n.pt"

# ══════════════════════════════════════════════════════════════════════════════
#  CALIBRACIÓN — ajustá estos valores según tu PC, cámara y distancia de uso
# ══════════════════════════════════════════════════════════════════════════════

# Longitud focal de tu cámara en píxeles.
# Calculala con tools/calibrate_camera.py o usá la aproximación automática (None).
# Ejemplo: FOCAL_PX = 615.0
FOCAL_PX: float | None = None

# Campo de visión horizontal de tu cámara en grados.
# Usado solo si FOCAL_PX = None. Webcam estándar ≈ 60-70°. RPi Camera ≈ 62°.
CAMERA_FOV_DEG: float = 65.0

# Ancho real del objeto de referencia en cm (para estimar distancia).
# Cambialo según el objeto que más uses. Celular ≈ 7.5, botella ≈ 7, taza ≈ 9.
OBJECT_REAL_WIDTH_CM: float = 7.5

# Umbral de confianza mínima para mostrar una detección (0.0 a 1.0).
# Subilo si hay muchos falsos positivos. Bajalo si no detecta bien.
CONF_THRESHOLD: float = 0.4

# Densidad de la grilla en píxeles. Más chico = más líneas.
GRID_STEP: int = 80

# Transparencia de la grilla (0.0 = invisible, 1.0 = sólida).
GRID_ALPHA: float = 0.18

# ══════════════════════════════════════════════════════════════════════════════

# ── Curated everyday COCO objects ────────────────────────────────────────────
OBJECTS = {
    "Personas y animales": [
        "person", "cat", "dog", "bird", "horse", "cow",
    ],
    "Electrónica": [
        "cell phone", "laptop", "tv", "keyboard", "mouse", "remote",
    ],
    "Muebles y hogar": [
        "chair", "couch", "bed", "dining table", "toilet", "potted plant",
    ],
    "Cocina y comida": [
        "cup", "bottle", "bowl", "fork", "knife", "spoon",
        "banana", "apple", "orange", "pizza", "cake", "sandwich",
        "microwave", "oven", "refrigerator", "sink",
    ],
    "Accesorios y objetos": [
        "backpack", "handbag", "umbrella", "book", "clock",
        "scissors", "toothbrush", "hair drier", "vase", "teddy bear",
    ],
    "Vehículos": [
        "car", "bicycle", "motorcycle", "bus", "truck",
    ],
}

# Flat ordered list used for cycling with ← →
FLAT_LIST: list[str] = []
for items in OBJECTS.values():
    FLAT_LIST.extend(items)

# ─────────────────────────────────────────────────────────────────────────────

BOX_COLOR = (0, 200, 255)


def print_menu() -> int:
    """Print grouped menu in terminal. Returns selected index."""
    print("\n" + "═" * 52)
    print("  DETECTOR DE OBJETOS — seleccioná qué detectar")
    print("═" * 52)

    idx = 0
    for category, items in OBJECTS.items():
        print(f"\n  {category}")
        print("  " + "─" * 40)
        for item in items:
            print(f"  [{idx:2d}]  {item}")
            idx += 1

    print("\n" + "═" * 52)
    while True:
        try:
            choice = input("  Ingresá el número del objeto (Enter = cell phone): ").strip()
            if choice == "":
                return FLAT_LIST.index("cell phone")
            n = int(choice)
            if 0 <= n < len(FLAT_LIST):
                return n
            print(f"  Número inválido. Ingresá entre 0 y {len(FLAT_LIST)-1}.")
        except ValueError:
            print("  Ingresá un número.")


def estimate_focal(frame_w: int) -> float:
    if FOCAL_PX is not None:
        return FOCAL_PX
    return (frame_w / 2) / np.tan(np.radians(CAMERA_FOV_DEG / 2))


def real_distance(bbox_w_px: float, focal_px: float) -> float:
    return (OBJECT_REAL_WIDTH_CM * focal_px) / bbox_w_px if bbox_w_px > 0 else 0.0


def draw_grid(frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    for x in range(0, w, GRID_STEP):
        cv2.line(overlay, (x, 0), (x, h), (100, 100, 100), 1)
    for y in range(0, h, GRID_STEP):
        cv2.line(overlay, (0, y), (w, y), (100, 100, 100), 1)
    cv2.addWeighted(overlay, GRID_ALPHA, frame, 1 - GRID_ALPHA, 0, frame)


def draw_box(frame, bbox, conf, dist_cm, cx, cy, label):
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)

    # Corner accents
    s = 14
    for ax, ay, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1),
                            (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(frame, (ax, ay), (ax + dx * s, ay), BOX_COLOR, 3)
        cv2.line(frame, (ax, ay), (ax, ay + dy * s), BOX_COLOR, 3)

    # Label bar
    tag = f"{label.upper()}  {conf:.0%}  ~{dist_cm:.0f}cm"
    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), BOX_COLOR, -1)
    cv2.putText(frame, tag, (x1 + 3, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # Center crosshair + coords
    cv2.drawMarker(frame, (int(cx), int(cy)), BOX_COLOR, cv2.MARKER_CROSS, 16, 2)
    cv2.putText(frame, f"({cx:.0f}, {cy:.0f})", (int(cx) + 10, int(cy) - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, BOX_COLOR, 1)


def draw_hud(frame, target: str, obj_idx: int, total: int, fps: float, count: int):
    h = frame.shape[0]
    # Top bar
    cv2.putText(frame, f"FPS {fps:.1f}   detectados: {count}", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 220), 2)
    # Bottom bar: current object + navigation hint
    nav = f"[{obj_idx}/{total-1}] {target}   <← →> cambiar objeto   Q salir"
    cv2.putText(frame, nav, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)


def run(source, conf_threshold: float = CONF_THRESHOLD, start_idx: int = 0):
    model  = YOLO(MODEL_NAME)
    cap    = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("No se puede abrir la fuente de video.")
        return

    ret, first = cap.read()
    if not ret:
        return
    H, W   = first.shape[:2]
    focal  = estimate_focal(W)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    obj_idx   = start_idx
    prev_time = time.time()

    print(f"\nDetectando: {FLAT_LIST[obj_idx]!r}  — presioná ← → para cambiar, Q para salir.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── mirror mode ──────────────────────────────────────────────────────
        frame = cv2.flip(frame, 1)
        # ─────────────────────────────────────────────────────────────────────

        target = FLAT_LIST[obj_idx]
        results = model(frame, conf=CONF_THRESHOLD, verbose=False)[0]

        draw_grid(frame)

        count = 0
        for box in results.boxes:
            if model.names[int(box.cls)] != target:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            dist = real_distance(x2 - x1, focal)
            draw_box(frame, (x1, y1, x2, y2), float(box.conf), dist, cx, cy, target)
            count += 1

        fps = 1.0 / max(time.time() - prev_time, 1e-6)
        prev_time = time.time()
        draw_hud(frame, target, obj_idx, len(FLAT_LIST), fps, count)

        cv2.imshow("Detector de Objetos", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == 81 or key == ord("a"):   # ← arrow or A
            obj_idx = (obj_idx - 1) % len(FLAT_LIST)
            print(f"→ {FLAT_LIST[obj_idx]}")
        elif key == 83 or key == ord("d"):   # → arrow or D
            obj_idx = (obj_idx + 1) % len(FLAT_LIST)
            print(f"→ {FLAT_LIST[obj_idx]}")
        elif ord("0") <= key <= ord("9"):
            digit = key - ord("0")
            if digit < len(FLAT_LIST):
                obj_idx = digit
                print(f"→ {FLAT_LIST[obj_idx]}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=0)
    parser.add_argument("--conf",   type=float, default=0.4)
    args   = parser.parse_args()
    source = int(args.source) if str(args.source).isdigit() else args.source

    start = print_menu()
    run(source, args.conf, start)
