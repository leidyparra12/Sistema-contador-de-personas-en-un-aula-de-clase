import os

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"  # oculta los avisos "WARN" de OpenCV

import csv
import sys
import time
import platform
from pathlib import Path

import cv2

# Indice de la C270 (el mismo numero que le funciono en probar_camara.py)
INDICE_CAMARA = 1
ANCHO, ALTO = 1280, 720

CARPETA = Path("videos_prueba")
CSV_RUTA = CARPETA / "conteo_real.csv"


def abrir_camara(indice):
    sistema = platform.system()
    if sistema == "Windows":
        return cv2.VideoCapture(indice, cv2.CAP_DSHOW)
    if sistema == "Linux":
        return cv2.VideoCapture(indice, cv2.CAP_V4L2)
    return cv2.VideoCapture(indice)


def siguiente_numero():
    """Numero del proximo clip, segun los que ya existan en la carpeta."""
    mayor = 0
    for archivo in CARPETA.glob("clip_*.mp4"):
        try:
            mayor = max(mayor, int(archivo.stem.split("_")[1]))
        except (IndexError, ValueError):
            pass
    return mayor + 1


def registrar_conteo(nombre):
    """Pregunta el conteo real del clip y lo guarda en el CSV."""
    print(f"\n--- Conteo REAL de {nombre} (Enter para omitir) ---")
    entradas = input("Personas que ENTRARON: ").strip()
    salidas = input("Personas que SALIERON: ").strip()
    escenario = input("Escenario (ej. una persona, varias juntas, poca luz): ").strip()

    es_nuevo = not CSV_RUTA.exists()
    with open(CSV_RUTA, "a", newline="", encoding="utf-8-sig") as f:
        escritor = csv.writer(f)
        if es_nuevo:
            escritor.writerow(["clip", "entradas_reales", "salidas_reales", "escenario"])
        escritor.writerow([nombre, entradas, salidas, escenario])
    print(f"Registrado en {CSV_RUTA}")
    print("Vuelva a la ventana del video para seguir (ESPACIO graba otro clip).\n")


def medir_fps(cap, n=30):
    """Mide los FPS reales de la camara para grabar videos a la velocidad correcta."""
    for _ in range(10):  # descartar fotogramas iniciales
        cap.read()
    inicio = time.time()
    for _ in range(n):
        cap.read()
    fps = n / (time.time() - inicio)
    return max(5.0, min(fps, 60.0))


# ---------- Preparacion ----------
indice = int(sys.argv[1]) if len(sys.argv) > 1 else INDICE_CAMARA
CARPETA.mkdir(exist_ok=True)

cap = abrir_camara(indice)
if not cap.isOpened():
    print(f"No se pudo abrir la camara {indice}.")
    print("Revise el indice con: python probar_camara.py listar")
    sys.exit(1)

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, ANCHO)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO)

ok, frame = cap.read()
if not ok:
    print("No se pudo leer imagen de la camara.")
    sys.exit(1)
alto_real, ancho_real = frame.shape[:2]

print(f"Camara {indice} abierta a {ancho_real}x{alto_real}. Midiendo FPS...")
fps = medir_fps(cap)
print(f"Los clips se grabaran a {fps:.1f} FPS.")
print("ESPACIO: iniciar/detener un clip | q: salir\n")

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
grabando = False
writer = None
nombre_actual = None
inicio_grab = None

# ---------- Bucle principal ----------
while True:
    ok, frame = cap.read()
    if not ok:
        print("No se pudo leer un fotograma de la camara.")
        break

    mostrar = frame.copy()
    if grabando:
        writer.write(frame)  # se guarda el fotograma limpio, sin textos
        segundos = time.time() - inicio_grab
        cv2.circle(mostrar, (30, 30), 10, (0, 0, 255), -1)
        cv2.putText(mostrar, f"REC {segundos:4.1f}s  {nombre_actual}", (50, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.putText(mostrar, "ESPACIO: detener", (15, alto_real - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    else:
        cv2.putText(mostrar, "ESPACIO: grabar | q: salir", (15, alto_real - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Grabar clips de prueba", mostrar)
    tecla = cv2.waitKey(1) & 0xFF

    if tecla == ord(" "):
        if not grabando:
            nombre_actual = f"clip_{siguiente_numero():02d}.mp4"
            writer = cv2.VideoWriter(str(CARPETA / nombre_actual), fourcc, fps,
                                     (ancho_real, alto_real))
            grabando = True
            inicio_grab = time.time()
            print(f"Grabando {nombre_actual}...")
        else:
            grabando = False
            duracion = time.time() - inicio_grab
            writer.release()
            writer = None
            print(f"Guardado {nombre_actual} ({duracion:.1f} s)")
            registrar_conteo(nombre_actual)
    elif tecla == ord("q"):
        break

# ---------- Cierre ----------
if writer is not None:
    writer.release()
    print(f"Clip {nombre_actual} guardado (sin conteo real registrado).")
cap.release()
cv2.destroyAllWindows()
print("Listo. Los videos estan en la carpeta videos_prueba.")