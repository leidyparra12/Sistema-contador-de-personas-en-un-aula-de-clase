import os

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"  # oculta los avisos "WARN" de OpenCV

import sys
import time
import platform
from pathlib import Path

import cv2
from ultralytics import YOLO

# ---------- Parametros (se pueden ajustar) ----------
INDICE_CAMARA = 0            # indice de la C270 (el mismo de probar_camara.py)
ANCHO, ALTO = 1280, 720      # resolucion solicitada a la webcam
MODELO = "yolo11n.pt"        # variante "nano": la mas liviana. Se descarga sola la primera vez
CONFIANZA = 0.40             # umbral minimo para aceptar una deteccion (0 a 1)
TAM_IMAGEN = 640             # tamano de entrada del modelo


def abrir_camara(indice):
    sistema = platform.system()
    if sistema == "Windows":
        cap = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(indice)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, ANCHO)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO)
    return cap


def etiqueta(img, texto, x, y, color_fondo=(0, 0, 0), color_texto=(255, 255, 255)):
    """Dibuja un texto con fondo para que se lea sobre cualquier imagen."""
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), base = cv2.getTextSize(texto, fuente, 0.7, 2)
    cv2.rectangle(img, (x, y - h - base), (x + w + 8, y + base), color_fondo, -1)
    cv2.putText(img, texto, (x + 4, y), fuente, 0.7, color_texto, 2)


# ---------- Fuente de video ----------
fuente = sys.argv[1] if len(sys.argv) > 1 else str(INDICE_CAMARA)
if fuente.isdigit():
    cap = abrir_camara(int(fuente))
    descripcion = f"camara {fuente}"
else:
    if not Path(fuente).exists():
        print(f"No existe el archivo de video: {fuente}")
        sys.exit(1)
    cap = cv2.VideoCapture(fuente)
    descripcion = f"video {fuente}"

if not cap.isOpened():
    print(f"No se pudo abrir la fuente: {descripcion}")
    print("Si es la webcam, revise el indice con: python probar_camara.py listar")
    sys.exit(1)

# ---------- Modelo ----------
print(f"Cargando el modelo {MODELO} (la primera vez se descarga, requiere internet)...")
modelo = YOLO(MODELO)
print(f"Modelo listo. Fuente: {descripcion}. Teclas: q salir | s captura")

fps = 0.0
capturas = 0

while True:
    ok, frame = cap.read()
    if not ok:
        print("Fin del video o no se pudo leer un fotograma.")
        break

    t0 = time.time()
    # classes=[0] -> solo la clase "persona" del conjunto COCO
    resultado = modelo.predict(frame, classes=[0], conf=CONFIANZA,
                               imgsz=TAM_IMAGEN, verbose=False)[0]

    for caja in resultado.boxes:
        x1, y1, x2, y2 = (int(v) for v in caja.xyxy[0].tolist())
        conf = float(caja.conf[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(frame, f"{conf:.2f}", (x1, max(y1 - 6, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)

    dt = time.time() - t0
    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

    etiqueta(frame, f"Personas detectadas: {len(resultado.boxes)}", 10, 30)
    etiqueta(frame, f"{fps:.1f} FPS de procesamiento | {dt * 1000:.0f} ms", 10, 62)
    cv2.imshow("Deteccion de personas (YOLO)", frame)

    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break
    if tecla == ord("s"):
        capturas += 1
        nombre = f"deteccion_{capturas:02d}.jpg"
        cv2.imwrite(nombre, frame)
        print(f"Captura guardada: {nombre}")

cap.release()
cv2.destroyAllWindows()