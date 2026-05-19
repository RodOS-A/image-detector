# Image Detector

Detector de objetos en tiempo real usando tu webcam. No necesitás entrenar ningún modelo — usa YOLOv8 pre-entrenado en COCO, que ya reconoce 41 objetos cotidianos.

## Qué hace

- Detecta objetos en el video de tu webcam en tiempo real
- Dibuja un bounding box alrededor de cada objeto detectado
- Muestra el **porcentaje del frame** que ocupa el objeto (sin calibración)
- Muestra la **distancia real en cm** si calibrás la cámara (una sola vez)
- Modo espejo activado (el video se ve como un selfie)
- Grilla de referencia superpuesta en el video

---

## Instalación

### 1. Clonar o descargar el repositorio

```bash
git clone https://github.com/RodOS-A/image-detector.git
cd image-detector
```

O descargarlo como ZIP desde GitHub → **Code → Download ZIP**.

### 2. Instalar dependencias

```bash
pip install -r requirements.txt
```

> La primera vez que corrés el script, YOLOv8 descarga el modelo `yolov8n.pt` (~6 MB) automáticamente.

---

## Uso

### Correr el detector

```bash
python detect_object.py
```

Al iniciar, aparece un **menú en la terminal** para elegir qué objeto detectar:

```
════════════════════════════════════════════════════
  DETECTOR DE OBJETOS — seleccioná qué detectar
════════════════════════════════════════════════════

  Personas y animales
  ────────────────────────────────────────────────
  [ 0]  person
  [ 1]  cat
  [ 2]  dog
  ...

  Electrónica
  [ 6]  cell phone
  [ 7]  laptop
  ...

  Número del objeto (Enter = cell phone):
```

Ingresá el número y presioná Enter. La cámara se abre en modo espejo.

### Cambiar la cámara

Si tenés más de una cámara conectada:

```bash
python detect_object.py --source 1   # segunda cámara
python detect_object.py --source 2   # tercera cámara
```

---

## Controles dentro de la ventana

| Tecla | Acción |
|-------|--------|
| `A` o `←` | Objeto anterior en la lista |
| `D` o `→` | Objeto siguiente en la lista |
| `C` | Calibrar distancia real (ver abajo) |
| `Q` | Salir |

---

## Cómo interpretar el display

Sobre cada objeto detectado aparece una etiqueta así:

```
CELL PHONE  92%  8.3% frame  ~47cm
```

| Dato | Significado |
|------|-------------|
| `CELL PHONE` | Clase del objeto detectado |
| `92%` | Confianza del modelo (qué tan seguro está) |
| `8.3% frame` | Porcentaje del frame que ocupa — funciona sin calibrar |
| `~47cm` | Distancia estimada en cm — requiere calibración |

### Referencia de distancia por % del frame

| % del frame | Distancia aproximada |
|-------------|---------------------|
| < 2% | Muy lejos |
| 2% – 8% | Distancia media |
| 8% – 20% | Cerca |
| > 20% | Muy cerca |

> Estos valores varían según el tamaño físico del objeto. Son una guía general.

---

## Calibración de distancia real (tecla C)

La calibración es **opcional**. Sin ella, el detector sigue funcionando y muestra el % del frame. Con calibración, también muestra la distancia en centímetros reales.

### Cómo calibrar

1. Elegí el objeto que querés detectar en el menú
2. Apuntá la cámara al objeto
3. **Medí con una regla** la distancia entre la cámara y el objeto (ej: 50 cm)
4. Presioná **`C`** mientras el objeto está visible en pantalla
5. Ingresá el número que mediste y presioná Enter

```
── CALIBRACIÓN ──────────────────────────────────
  Objeto activo: cell phone
  Ancho de referencia: 7.5 cm
  Bbox detectado: 92 px de ancho
  Ingresá la distancia real en cm (ej: 50): 50
  ✓ focal_px calculado = 613.50
  Para guardarlo permanentemente, copiá en el config:
    FOCAL_PX = 613.50
─────────────────────────────────────────────────
```

### Guardar la calibración permanentemente

La calibración dura hasta que cerrás el programa. Para que persista entre sesiones, abrí `detect_object.py` y cambiá esta línea en la sección de configuración:

```python
# Antes (sin calibrar):
FOCAL_PX: float | None = None

# Después (con tu valor calculado):
FOCAL_PX = 613.50
```

> El valor de `FOCAL_PX` es único para cada cámara y resolución. Si cambiás de cámara o resolución, calibrá de nuevo.

---

## Configuración avanzada

Todos los parámetros ajustables están al inicio de `detect_object.py`, bien comentados:

| Variable | Qué hace | Default |
|----------|----------|---------|
| `FOCAL_PX` | Focal de la cámara en píxeles. `None` = estimación automática | `None` |
| `CAMERA_FOV_DEG` | Campo de visión horizontal de la cámara. Webcam estándar: 60-70° | `65.0` |
| `OBJECT_REAL_WIDTH_CM` | Ancho real del objeto de referencia en cm | `7.5` |
| `CONF_THRESHOLD` | Confianza mínima para mostrar una detección (0.0–1.0) | `0.4` |
| `GRID_STEP` | Píxeles entre líneas de la grilla | `80` |
| `GRID_ALPHA` | Transparencia de la grilla (0=invisible, 1=sólida) | `0.18` |

### Ajustar `CONF_THRESHOLD`

- **Muchos falsos positivos** (detecta cosas que no son el objeto) → subir a `0.6` o `0.7`
- **No detecta bien** (no aparece el bounding box) → bajar a `0.25` o `0.3`

### Ajustar `OBJECT_REAL_WIDTH_CM`

Cambialo según el objeto que usés para calibrar:

```python
OBJECT_REAL_WIDTH_CM = 7.5   # celular estándar
OBJECT_REAL_WIDTH_CM = 7.0   # botella de agua
OBJECT_REAL_WIDTH_CM = 9.0   # taza de café
OBJECT_REAL_WIDTH_CM = 30.0  # pantalla de laptop
```

---

## Objetos detectables

| Categoría | Objetos |
|-----------|---------|
| Personas y animales | person, cat, dog, bird, horse, cow |
| Electrónica | cell phone, laptop, tv, keyboard, mouse, remote |
| Muebles y hogar | chair, couch, bed, dining table, toilet, potted plant |
| Cocina y comida | cup, bottle, bowl, fork, knife, spoon, banana, apple, orange, pizza, cake, sandwich, microwave, oven, refrigerator, sink |
| Accesorios y objetos | backpack, handbag, umbrella, book, clock, scissors, toothbrush, hair drier, vase, teddy bear |
| Vehículos | car, bicycle, motorcycle, bus, truck |

---

## Requisitos del sistema

- Python 3.10 o superior
- Webcam (integrada o USB)
- ~500 MB de RAM libres para el modelo
- No se necesita GPU (corre en CPU, ~15-25 FPS en una PC de gama media)
