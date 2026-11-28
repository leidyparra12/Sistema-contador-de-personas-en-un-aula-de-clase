import sys
import time
import platform

import cv2

# Indice de la webcam externa. En un portatil, la camara integrada suele ser 0
# y la webcam USB suele ser 1. Cambie este numero si en su equipo es otro.
INDICE_CAMARA = 1
ANCHO, ALTO = 1250, 620
MAX_INDICES = 6


def abrir_camara(indice):
    sistema = platform.system()
    if sistema == "Windows":
        cap = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
        cap = cv2.VideoCapture(indice)
    return cap


def listar_camaras():
    disponibles = []
    for i in range(MAX_INDICES):
        cap = abrir_camara(i)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                disponibles.append(i)
        cap.release()
    return disponibles


argumento = sys.argv[1].lower() if len(sys.argv) > 1 else None

if argumento == "listar":
    disponibles = listar_camaras()
    if disponibles:
        print("Camaras disponibles (indices):", disponibles)
        print("Pruebe cada una con: python probar_camara.py <indice>")
    else:
        print("No se detecto ninguna camara.")
    sys.exit(0)

if argumento == "auto":
    disponibles = listar_camaras()
    if not disponibles:
        print("No se detecto ninguna camara.")
        sys.exit(1)
    indice = disponibles[-1]
    print(f"Camaras disponibles: {disponibles}. Se usara la {indice}.")
elif argumento is not None:
    indice = int(argumento)
else:
    indice = INDICE_CAMARA

cap = abrir_camara(indice)
if not cap.isOpened():
    print(f"No se pudo abrir la camara {indice}.")
    disponibles = listar_camaras()
    if disponibles:
        print(f"Camaras disponibles: {disponibles}")
        print("Pruebe con: python probar_camara.py <indice>  (o python probar_camara.py auto)")
    else:
        print("No se detecto ninguna camara. Verifique la conexion USB y que")
        print("ninguna otra aplicacion (Zoom, Meet, Teams) este usando la camara.")
    sys.exit(1)

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, ANCHO)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO)

ancho_real = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
alto_real = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Camara abierta: indice {indice}")
print(f"Resolucion solicitada: {ANCHO}x{ALTO}")
print(f"Resolucion obtenida:   {ancho_real}x{alto_real}")
print("Midiendo los FPS reales durante los primeros 100 fotogramas...")

for _ in range(10):
    cap.read()

fotogramas = 0
fps_medido = None
inicio = time.time()
fotos = 0

while True:
    ok, frame = cap.read()
    if not ok:
        print("No se pudo leer un fotograma de la camara.")
        break

    fotogramas += 1
    if fps_medido is None and fotogramas == 100:
        fps_medido = fotogramas / (time.time() - inicio)
        print(f"FPS reales medidos: {fps_medido:.1f}")

    texto = f"Camara {indice} | {ancho_real}x{alto_real}"
    if fps_medido:
        texto += f" | {fps_medido:.1f} FPS"
    cv2.putText(frame, texto, (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 255, 0), 2)
    cv2.putText(frame, "q: salir | s: foto", (15, alto_real - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Prueba de camara", frame)
    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break
    if tecla == ord("s"):
        fotos += 1
        nombre = f"captura_{fotos:02d}.jpg"
        cv2.imwrite(nombre, frame)
        print(f"Foto guardada: {nombre}")

cap.release()
cv2.destroyAllWindows()