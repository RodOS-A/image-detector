"""
detect_object.py — Detector de objetos con webcam usando YOLOv8 (COCO).

No necesitás entrenar nada: el modelo ya viene pre-entrenado con 80 tipos
de objetos del mundo real (personas, celulares, sillas, animales, etc.).

Controles en la ventana de la cámara:
  ← / → (o A / D)  : cambiar el objeto a detectar
  C                 : calibrar distancia real (ver sección CALIBRACIÓN abajo)
  Q                 : salir
"""

import argparse
import time
import cv2
import numpy as np
from ultralytics import YOLO

# ──────────────────────────────────────────────────────────────────────────────
#  MODELO
# ──────────────────────────────────────────────────────────────────────────────
# yolov8n.pt = versión "nano" de YOLOv8, la más rápida y liviana.
# Se descarga automáticamente (~6 MB) la primera vez que corrés el script.
# Alternativas más precisas pero más lentas: yolov8s.pt, yolov8m.pt, yolov8l.pt
MODEL_NAME = "yolov8n.pt"

# ══════════════════════════════════════════════════════════════════════════════
#  CALIBRACIÓN — ajustá estos valores según tu equipo
# ══════════════════════════════════════════════════════════════════════════════

# Longitud focal de tu cámara en píxeles.
# Es un valor único para cada cámara/resolución. Calculala con la tecla C
# mientras el programa corre (ver instrucciones en el README).
# Si dejás None, el programa la estima a partir de CAMERA_FOV_DEG.
# Ejemplo después de calibrar: FOCAL_PX = 613.5
FOCAL_PX: float | None = None

# Campo de visión horizontal de la cámara en grados.
# Solo se usa si FOCAL_PX = None (estimación automática).
# Webcam de laptop estándar: 60-70°  |  Cámara RPi: ~62°  |  GoPro: ~120°
CAMERA_FOV_DEG: float = 65.0

# Ancho real del objeto que usás como referencia para la distancia (en cm).
# Este valor solo importa si querés ver distancia en cm (no el % del frame).
# Cambialo según el objeto que más uses:
#   Celular estándar  ≈ 7.5 cm
#   Botella de agua   ≈ 7.0 cm
#   Taza de café      ≈ 9.0 cm
#   Laptop (pantalla) ≈ 30.0 cm
OBJECT_REAL_WIDTH_CM: float = 7.5

# Confianza mínima para mostrar una detección (0.0 a 1.0).
# Si ves demasiados falsos positivos → subilo (ej: 0.6)
# Si el modelo no detecta bien → bajalo (ej: 0.25)
CONF_THRESHOLD: float = 0.4

# Densidad de la grilla de fondo en píxeles entre cada línea.
# Más chico = más líneas = más denso. Recomendado: 60-100.
GRID_STEP: int = 80

# Transparencia de la grilla (0.0 = invisible, 1.0 = sólida opaca).
GRID_ALPHA: float = 0.18

# ══════════════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────────────
#  LISTA DE OBJETOS DETECTABLES (subconjunto curado de COCO)
# ──────────────────────────────────────────────────────────────────────────────
# COCO tiene 80 clases en total. Acá están las más útiles para uso cotidiano,
# agrupadas por categoría para el menú de selección.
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

# Lista plana del diccionario anterior para poder navegar con ← →
FLAT_LIST: list[str] = []
for items in OBJECTS.values():
    FLAT_LIST.extend(items)

# Color del bounding box y textos de detección (formato BGR de OpenCV)
BOX_COLOR = (0, 200, 255)   # naranja


# ──────────────────────────────────────────────────────────────────────────────
#  MATEMÁTICA DE DISTANCIA — modelo pinhole (cámara estenopeica)
# ──────────────────────────────────────────────────────────────────────────────

def get_focal(frame_w: int) -> float:
    """
    Devuelve la longitud focal en píxeles.

    Si FOCAL_PX fue calibrado (no es None), usa ese valor directo.
    Si no, lo estima a partir del campo de visión de la cámara:

        focal_px = (ancho_frame / 2) / tan(FOV / 2)

    Esta fórmula viene de la geometría de una cámara pinhole:
    imagina un triángulo donde el vértice es la lente, la base es
    el sensor (ancho del frame) y el ángulo en el vértice es el FOV.
    """
    if FOCAL_PX is not None:
        return FOCAL_PX
    return (frame_w / 2) / np.tan(np.radians(CAMERA_FOV_DEG / 2))


def calibrate_focal(bbox_w_px: float, real_distance_cm: float) -> float:
    """
    Calcula focal_px a partir de una medición de referencia.

    Fórmula: focal = (ancho_real_cm × bbox_ancho_px) / distancia_real_cm

    Cómo funciona: si sabemos que el objeto mide OBJECT_REAL_WIDTH_CM cm
    de ancho y en la imagen ocupa bbox_w_px píxeles estando a
    real_distance_cm cm, podemos despejar la focal de la ecuación de distancia.
    """
    return (OBJECT_REAL_WIDTH_CM * bbox_w_px) / real_distance_cm


def real_distance_cm(bbox_w_px: float, focal_px: float) -> float:
    """
    Estima la distancia real al objeto en centímetros usando el modelo pinhole:

        distancia = (ancho_real_cm × focal_px) / ancho_bbox_px

    Intuición: si el objeto se ve el doble de grande (bbox el doble de ancho),
    está a la mitad de distancia. Relación inversa perfecta.
    Requiere que OBJECT_REAL_WIDTH_CM esté configurado correctamente.
    """
    if bbox_w_px <= 0:
        return 0.0
    return (OBJECT_REAL_WIDTH_CM * focal_px) / bbox_w_px


def frame_coverage_pct(bbox_w: float, bbox_h: float, frame_w: int, frame_h: int) -> float:
    """
    Calcula qué porcentaje del frame ocupa el bounding box.

        % = (área_bbox / área_frame) × 100

    No requiere calibración. Funciona igual en cualquier cámara y resolución.
    Valores de referencia aproximados:
      < 2%   → objeto muy lejos
      2-8%   → distancia media
      8-20%  → objeto cerca
      > 20%  → objeto muy cerca / llenando el frame
    """
    return (bbox_w * bbox_h) / (frame_w * frame_h) * 100.0


# ──────────────────────────────────────────────────────────────────────────────
#  DIBUJO — funciones de overlay sobre el frame
# ──────────────────────────────────────────────────────────────────────────────

def draw_grid(frame: np.ndarray) -> None:
    """
    Dibuja una grilla semitransparente sobre el frame.

    Técnica: dibuja las líneas en una copia del frame (overlay), luego
    mezcla esa copia con el frame original usando addWeighted():
        frame_final = overlay × GRID_ALPHA + frame × (1 - GRID_ALPHA)
    Así las líneas son visibles pero no tapan el video.
    """
    h, w = frame.shape[:2]
    overlay = frame.copy()
    for x in range(0, w, GRID_STEP):
        cv2.line(overlay, (x, 0), (x, h), (100, 100, 100), 1)
    for y in range(0, h, GRID_STEP):
        cv2.line(overlay, (0, y), (w, y), (100, 100, 100), 1)
    cv2.addWeighted(overlay, GRID_ALPHA, frame, 1 - GRID_ALPHA, 0, frame)


def draw_box(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    conf: float,
    dist_cm: float,
    coverage_pct: float,
    cx: float,
    cy: float,
    label: str,
    is_calibrated: bool,
) -> None:
    """
    Dibuja el bounding box con etiqueta, métricas y cruz central.

    Muestra SIEMPRE: nombre del objeto, confianza, % del frame.
    Muestra SOLO si calibrado: distancia en cm.
    """
    x1, y1, x2, y2 = bbox

    # Rectángulo principal del bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)

    # Acentos en las 4 esquinas para un look más limpio
    s = 14
    for ax, ay, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1),
                            (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(frame, (ax, ay), (ax + dx * s, ay), BOX_COLOR, 3)
        cv2.line(frame, (ax, ay), (ax, ay + dy * s), BOX_COLOR, 3)

    # Etiqueta: siempre muestra % del frame; cm solo si fue calibrado
    if is_calibrated:
        tag = f"{label.upper()}  {conf:.0%}  {coverage_pct:.1f}% frame  ~{dist_cm:.0f}cm"
    else:
        tag = f"{label.upper()}  {conf:.0%}  {coverage_pct:.1f}% frame  (presioná C para cm)"

    # Fondo de color detrás del texto para legibilidad
    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), BOX_COLOR, -1)
    cv2.putText(frame, tag, (x1 + 3, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    # Cruz en el centro exacto del bbox con coordenadas en píxeles
    cv2.drawMarker(frame, (int(cx), int(cy)), BOX_COLOR, cv2.MARKER_CROSS, 16, 2)
    cv2.putText(frame, f"({cx:.0f}, {cy:.0f})", (int(cx) + 10, int(cy) - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, BOX_COLOR, 1)


def draw_hud(
    frame: np.ndarray,
    target: str,
    obj_idx: int,
    fps: float,
    count: int,
    is_calibrated: bool,
) -> None:
    """
    HUD (heads-up display): información general en los bordes del frame.
    - Arriba izquierda: FPS y cantidad de objetos detectados
    - Arriba derecha: estado de calibración
    - Abajo: objeto activo y controles
    """
    h, w = frame.shape[:2]

    # FPS y conteo (arriba izquierda)
    cv2.putText(frame, f"FPS {fps:.1f}   detectados: {count}",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 220), 2)

    # Estado de calibración (arriba derecha)
    cal_text = "CAL: OK" if is_calibrated else "CAL: presioná C"
    cal_color = (0, 220, 0) if is_calibrated else (0, 140, 255)
    (tw, _), _ = cv2.getTextSize(cal_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.putText(frame, cal_text, (w - tw - 10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, cal_color, 2)

    # Objeto activo y controles (abajo)
    nav = f"[{obj_idx}/{len(FLAT_LIST)-1}] {target}   A/D cambiar   C calibrar   Q salir"
    cv2.putText(frame, nav, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)


# ──────────────────────────────────────────────────────────────────────────────
#  MENÚ DE SELECCIÓN (terminal)
# ──────────────────────────────────────────────────────────────────────────────

def print_menu() -> int:
    """
    Muestra el menú agrupado en la terminal y devuelve el índice elegido.
    El índice corresponde a la posición en FLAT_LIST.
    """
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
            choice = input("  Número del objeto (Enter = cell phone): ").strip()
            if choice == "":
                return FLAT_LIST.index("cell phone")
            n = int(choice)
            if 0 <= n < len(FLAT_LIST):
                return n
            print(f"  Número inválido. Usá entre 0 y {len(FLAT_LIST)-1}.")
        except ValueError:
            print("  Ingresá un número.")


# ──────────────────────────────────────────────────────────────────────────────
#  LOOP PRINCIPAL
# ──────────────────────────────────────────────────────────────────────────────

def run(source, start_idx: int):
    # Cargamos el modelo UNA sola vez antes del loop.
    # Cargarlo adentro del loop sería ~2 segundos de delay por frame.
    model = YOLO(MODEL_NAME)
    cap   = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("No se puede abrir la fuente de video.")
        return

    # Leemos un frame de prueba para conocer la resolución de la cámara
    ret, first = cap.read()
    if not ret:
        print("No se puede leer la cámara.")
        return
    H, W = first.shape[:2]

    # Calculamos la focal inicial (estimada o calibrada según config)
    focal = get_focal(W)
    # is_calibrated = True si FOCAL_PX fue seteado manualmente en el config
    is_calibrated = FOCAL_PX is not None

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)   # rebobinar al primer frame

    obj_idx   = start_idx
    prev_time = time.time()

    print(f"\nDetectando: {FLAT_LIST[obj_idx]!r}")
    print("Controles: A/D = cambiar objeto   C = calibrar   Q = salir\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── MODO ESPEJO ───────────────────────────────────────────────────────
        # cv2.flip(frame, 1) invierte horizontalmente (eje Y).
        # Hace que el video se vea como un espejo, igual que la cámara frontal
        # de un celular. Sin esto, los movimientos aparecen invertidos.
        frame = cv2.flip(frame, 1)
        # ─────────────────────────────────────────────────────────────────────

        target = FLAT_LIST[obj_idx]

        # ── DETECCIÓN ─────────────────────────────────────────────────────────
        # model() corre YOLOv8 sobre el frame y devuelve todos los objetos
        # detectados con confianza >= CONF_THRESHOLD.
        # [0] toma solo el resultado del primer (y único) frame enviado.
        results = model(frame, conf=CONF_THRESHOLD, verbose=False)[0]
        # ─────────────────────────────────────────────────────────────────────

        draw_grid(frame)

        count = 0
        for box in results.boxes:
            # Filtramos: solo mostramos el objeto seleccionado actualmente
            if model.names[int(box.cls)] != target:
                continue

            # Coordenadas del bounding box en píxeles absolutos
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            bw = x2 - x1   # ancho del bbox en píxeles
            bh = y2 - y1   # alto del bbox en píxeles
            cx = (x1 + x2) / 2   # centro horizontal exacto
            cy = (y1 + y2) / 2   # centro vertical exacto

            # Distancia estimada en cm (requiere calibración o FOV correcto)
            dist = real_distance_cm(bw, focal)

            # Porcentaje del frame que ocupa el objeto (no requiere calibración)
            coverage = frame_coverage_pct(bw, bh, W, H)

            draw_box(frame, (x1, y1, x2, y2), float(box.conf),
                     dist, coverage, cx, cy, target, is_calibrated)
            count += 1

        # Calculamos FPS midiendo el tiempo entre frames
        fps = 1.0 / max(time.time() - prev_time, 1e-6)
        prev_time = time.time()

        draw_hud(frame, target, obj_idx, fps, count, is_calibrated)
        cv2.imshow("Image Detector", frame)

        # ── CONTROLES DE TECLADO ──────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == 81 or key == ord("a"):   # ← o A: objeto anterior
            obj_idx = (obj_idx - 1) % len(FLAT_LIST)
            print(f"→ {FLAT_LIST[obj_idx]}")

        elif key == 83 or key == ord("d"):   # → o D: objeto siguiente
            obj_idx = (obj_idx + 1) % len(FLAT_LIST)
            print(f"→ {FLAT_LIST[obj_idx]}")

        elif ord("0") <= key <= ord("9"):    # número directo: saltar al índice
            digit = key - ord("0")
            if digit < len(FLAT_LIST):
                obj_idx = digit
                print(f"→ {FLAT_LIST[obj_idx]}")

        elif key == ord("c"):
            # ── CALIBRACIÓN DE UN TOQUE ───────────────────────────────────────
            # Para calibrar: el objeto debe estar visible en cámara.
            # Medís con una regla la distancia real entre la cámara y el objeto.
            # Ingresás ese número → el programa calcula y guarda focal_px.
            #
            # Por qué funciona: la ecuación de distancia tiene 4 variables.
            # Con 3 conocidas (tamaño_real, bbox_px, distancia_real) despejamos
            # la focal: focal = (tamaño_real × bbox_px) / distancia_real
            # ─────────────────────────────────────────────────────────────────
            print("\n── CALIBRACIÓN ──────────────────────────────────")
            print(f"  Objeto activo: {target}")
            print(f"  Ancho de referencia: {OBJECT_REAL_WIDTH_CM} cm")
            print(f"  Apuntá la cámara al objeto y medí la distancia con una regla.")

            # Buscamos el bbox más grande del objeto actual en el último frame
            best_box = None
            best_area = 0
            for box in results.boxes:
                if model.names[int(box.cls)] != target:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                area = (x2 - x1) * (y2 - y1)
                if area > best_area:
                    best_area = area
                    best_box = (x1, y1, x2, y2)

            if best_box is None:
                print(f"  No se detecta '{target}' ahora. Apuntá la cámara al objeto primero.")
                print("─────────────────────────────────────────────────\n")
                continue

            bw_cal = best_box[2] - best_box[0]
            print(f"  Bbox detectado: {bw_cal} px de ancho")

            try:
                dist_input = input("  Ingresá la distancia real en cm (ej: 50): ").strip()
                dist_cal   = float(dist_input)
                new_focal  = calibrate_focal(bw_cal, dist_cal)
                focal        = new_focal
                is_calibrated = True
                print(f"  ✓ focal_px calculado = {new_focal:.2f}")
                print(f"  Para guardarlo permanentemente, copiá en el config:")
                print(f"    FOCAL_PX = {new_focal:.2f}")
            except ValueError:
                print("  Valor inválido. Ingresá solo números (ej: 50 o 48.5).")
            print("─────────────────────────────────────────────────\n")
        # ─────────────────────────────────────────────────────────────────────

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detector de objetos con webcam — YOLOv8 COCO")
    parser.add_argument("--source", default=0,
                        help="Índice de cámara (0=default) o path a un video")
    args   = parser.parse_args()
    source = int(args.source) if str(args.source).isdigit() else args.source

    start = print_menu()
    run(source, start)
