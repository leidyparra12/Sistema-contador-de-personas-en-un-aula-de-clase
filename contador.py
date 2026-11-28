"""python contador.p
Teclas en la ventana:
    l -> (re)definir la linea: haga clic en sus DOS extremos
    i -> invertir cual lado es "entrada" y cual "salida"
    f -> activar / desactivar las fotos de cada evento
    d -> mostrar / ocultar en gris las detecciones descartadas (manos, orejas, etc.)
    r -> reiniciar el aforo a 0 (pide confirmar con otra pulsacion de r)
    q -> salir

"""
import os

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"  # oculta los avisos "WARN" de OpenCV

import json
import platform
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from base_datos import BaseDatos
from logica_conteo import ContadorLinea

# ======================= PARAMETROS (se pueden ajustar) =======================
INDICE_CAMARA = 04            # indice de la C270 (el mismo de probar_camara.py)
ANCHO, ALTO = 1280, 720      # resolucion solicitada a la webcam
MODELO = "yolo11n.pt"        # variante "nano"
CONFIANZA = 0.50             # umbral minimo de deteccion (mas alto = menos falsos positivos)
TAM_IMAGEN = 640
TRACKER = "bytetrack.yaml"

# Filtro de "que parezca una persona" (descarta manos, orejas, objetos, partes del cuerpo).
# Una deteccion que no cumpla estas condiciones NO se cuenta (se ve en gris en pantalla).
ALTO_MIN_FRAC = 0.30         # la caja debe medir al menos 30% del alto de la imagen
AREA_MIN_FRAC = 0.03         # y al menos 3% del area de la imagen
RELACION_MAX = 1.0           # ancho/alto maximo (una persona de pie es mas alta que ancha)

AULA_NOMBRE = "Sala de computo 1"
CAPACIDAD = 30               # aforo maximo del salon (se muestra en pantalla)

# Ajustes del conteo (ver logica_conteo.py)
MARGEN_PX = 15               # zona muerta alrededor de la linea
MIN_FOTOGRAMAS = 4           # fotogramas que debe llevar un ID antes de poder contarse
ENFRIAMIENTO_S = 1.5         # segundos minimos entre dos eventos del mismo ID

# Fotos de los eventos (registro fotografico)
FOTOS_ACTIVAS = False        # False por defecto: se activa con la tecla f
DESENFOCAR_CABEZAS = True    # pixela la parte alta de cada persona detectada
CARPETA_FOTOS = Path("registros_foto")
DIAS_CONSERVAR_FOTOS = 30    # las carpetas de fotos mas viejas se borran al iniciar

ARCHIVO_LINEA = Path("linea.json")
BD_REAL = "conteo.db"
BD_PRUEBAS = "conteo_pruebas.db"
INTERVALO_BITACORA_S = 60    # cada cuanto se anota "funcionando" + FPS en la base de datos
# ==============================================================================

VENTANA = "Contador de personas"


def abrir_camara(indice):
    sistema = platform.system()
    if sistema == "Windows":
        cap = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
    elif sistema == "Linux":
        cap = cv2.VideoCapture(indice, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(indice)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, ANCHO)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO)
    return cap


# ---------------------------- linea guardada ----------------------------
def cargar_linea(ancho, alto):
    """Devuelve (p1, p2, invertir) si hay una linea guardada para esta resolucion; si no, None."""
    if not ARCHIVO_LINEA.exists():
        return None
    try:
        datos = json.loads(ARCHIVO_LINEA.read_text(encoding="utf-8"))
        if datos.get("resolucion") != [ancho, alto]:
            print(f"AVISO: la linea guardada es para otra resolucion {datos.get('resolucion')}; "
                  f"hay que dibujarla de nuevo ({ancho}x{alto}).")
            return None
        return tuple(datos["p1"]), tuple(datos["p2"]), bool(datos.get("invertir", False))
    except (ValueError, KeyError, OSError):
        print("AVISO: no se pudo leer linea.json; hay que dibujar la linea de nuevo.")
        return None


def guardar_linea(contador, ancho, alto):
    ARCHIVO_LINEA.write_text(json.dumps({
        "p1": list(contador.p1), "p2": list(contador.p2),
        "invertir": contador.invertir, "resolucion": [ancho, alto]}), encoding="utf-8")


# ------------------------------- dibujo --------------------------------
def texto(img, txt, x, y, escala=0.7, color=(255, 255, 255), grosor=2):
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), base = cv2.getTextSize(txt, fuente, escala, grosor)
    cv2.rectangle(img, (x, y - h - base), (x + w + 8, y + base), (0, 0, 0), -1)
    cv2.putText(img, txt, (x + 4, y), fuente, escala, color, grosor)


def dibujar_linea(img, contador):
    p1 = (int(contador.p1[0]), int(contador.p1[1]))
    p2 = (int(contador.p2[0]), int(contador.p2[1]))
    cv2.line(img, p1, p2, (0, 165, 255), 3)
    # flecha que indica hacia donde esta "adentro"
    mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
    ex, ey = contador.direccion_entrada()
    cv2.arrowedLine(img, (mx, my), (int(mx + ex * 70), int(my + ey * 70)), (0, 220, 0), 4, tipLength=0.35)
    texto(img, "ENTRADA", int(mx + ex * 80) - 40, int(my + ey * 80), 0.6, (0, 220, 0))


def pixelar_cabezas(img, cajas):
    """Pixela la parte alta de cada caja (donde esta la cabeza). Modifica 'img'."""
    alto_img, ancho_img = img.shape[:2]
    for x1, y1, x2, y2 in cajas:
        x1, x2 = max(0, int(x1)), min(ancho_img, int(x2))
        y1 = max(0, int(y1))
        y2 = min(alto_img, y1 + max(int(0.28 * (y2 - y1)), 24))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        zona = img[y1:y2, x1:x2]
        pequena = cv2.resize(zona, (max(1, (x2 - x1) // 12), max(1, (y2 - y1) // 12)),
                             interpolation=cv2.INTER_LINEAR)
        img[y1:y2, x1:x2] = cv2.resize(pequena, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def motivo_descarte(caja, ancho_img, alto_img):
    """Devuelve None si la caja parece una persona; si no, el motivo por el que se descarta."""
    x1, y1, x2, y2 = caja
    ancho, alto = x2 - x1, y2 - y1
    if alto < ALTO_MIN_FRAC * alto_img:
        return "muy baja"
    if ancho * alto < AREA_MIN_FRAC * ancho_img * alto_img:
        return "muy pequena"
    if ancho > RELACION_MAX * alto:
        return "forma"
    return None


# -------------------------------- fotos --------------------------------
def limpiar_fotos_viejas():
    if not CARPETA_FOTOS.exists():
        return
    limite = (datetime.now() - timedelta(days=DIAS_CONSERVAR_FOTOS)).date()
    for carpeta in CARPETA_FOTOS.iterdir():
        try:
            fecha = datetime.strptime(carpeta.name, "%Y-%m-%d").date()
        except ValueError:
            continue  # solo se tocan carpetas con nombre de fecha
        if carpeta.is_dir() and fecha < limite:
            shutil.rmtree(carpeta, ignore_errors=True)
            print(f"Foto(s) de {carpeta.name} eliminadas (mas de {DIAS_CONSERVAR_FOTOS} dias).")


def guardar_foto(frame, cajas, caja_evento, tipo, contador):
    """Guarda el fotograma del evento (con cabezas pixeladas) y devuelve la ruta."""
    img = frame.copy()
    if DESENFOCAR_CABEZAS:
        pixelar_cabezas(img, cajas)
    dibujar_linea(img, contador)
    x1, y1, x2, y2 = (int(v) for v in caja_evento)
    color = (0, 220, 0) if tipo == "entrada" else (0, 0, 255)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
    ahora = datetime.now()
    texto(img, f"{tipo.upper()}  {ahora.strftime('%Y-%m-%d %H:%M:%S')}", 10, 30, 0.8, color)

    carpeta = CARPETA_FOTOS / ahora.strftime("%Y-%m-%d")
    carpeta.mkdir(parents=True, exist_ok=True)
    base = f"{ahora.strftime('%H%M%S')}_{ahora.microsecond // 1000:03d}_{tipo}"
    ruta = carpeta / f"{base}.jpg"
    k = 2
    while ruta.exists():  # dos eventos en el mismo milisegundo: no sobrescribir
        ruta = carpeta / f"{base}_{k}.jpg"
        k += 1
    cv2.imwrite(str(ruta), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return str(ruta)


# --------------------------------- main ---------------------------------
def main():
    fuente = sys.argv[1] if len(sys.argv) > 1 else str(INDICE_CAMARA)
    es_video = not fuente.isdigit()

    if es_video:
        if not Path(fuente).exists():
            print(f"No existe el archivo de video: {fuente}")
            return 1
        cap = cv2.VideoCapture(fuente)
        ruta_bd = BD_PRUEBAS
        try:  # cada video de prueba empieza con la BD de pruebas vacia
            for sufijo in ("", "-wal", "-shm"):
                Path(ruta_bd + sufijo).unlink(missing_ok=True)
        except OSError:
            print(f"AVISO: no se pudo borrar {ruta_bd} (abierta en otro programa); se agregan datos a la existente.")
        fps_fuente = cap.get(cv2.CAP_PROP_FPS) or 30.0
    else:
        cap = abrir_camara(int(fuente))
        ruta_bd = BD_REAL
        fps_fuente = None

    if not cap.isOpened():
        print(f"No se pudo abrir la fuente: {fuente}")
        print("Si es la webcam, revise el indice con: python probar_camara.py listar")
        return 1

    ok, frame = cap.read()
    if not ok:
        print("No se pudo leer imagen de la fuente.")
        return 1
    alto_img, ancho_img = frame.shape[:2]

    bd = BaseDatos(ruta_bd)
    id_aula = bd.obtener_o_crear_aula(AULA_NOMBRE, CAPACIDAD)
    bd.registrar_sistema("info", f"Contador iniciado (fuente: {fuente}, {ancho_img}x{alto_img})", id_aula=id_aula)
    limpiar_fotos_viejas()

    print(f"Cargando el modelo {MODELO}...")
    modelo = YOLO(MODELO)
    print(f"Base de datos: {ruta_bd}" + ("  (MODO PRUEBA: no se mezcla con los datos reales)" if es_video else ""))
    print("Teclas: l linea | i invertir | f fotos | d descartadas | r reiniciar aforo | q salir")

    # ---- linea ----
    contador = None
    guardada = cargar_linea(ancho_img, alto_img)
    if guardada:
        contador = ContadorLinea(guardada[0], guardada[1], guardada[2], MARGEN_PX, MIN_FOTOGRAMAS, ENFRIAMIENTO_S)
        print("Linea cargada de linea.json")
    modo_definir = contador is None
    clics = []

    def al_clic(evento, x, y, banderas, param):
        if evento == cv2.EVENT_LBUTTONDOWN and modo_definir and len(clics) < 2:
            clics.append((x, y))

    cv2.namedWindow(VENTANA)
    cv2.setMouseCallback(VENTANA, al_clic)

    fotos_activas = FOTOS_ACTIVAS
    mostrar_descartadas = True   # tecla d: muestra en gris lo que el filtro descarta
    aforo = bd.aforo_actual(id_aula)
    mensaje, mensaje_hasta = "", 0.0
    confirmar_reinicio_hasta = 0.0
    n_frame = 0
    fps = 0.0
    fallos = 0
    ultima_bitacora = time.time()
    frame_actual = frame

    while True:
        # ---------- modo: definir la linea (video en pausa) ----------
        if modo_definir:
            vista = frame_actual.copy()
            for p in clics:
                cv2.circle(vista, p, 6, (0, 165, 255), -1)
            if len(clics) == 2:
                cv2.line(vista, clics[0], clics[1], (0, 165, 255), 3)
            texto(vista, "DEFINIR LINEA: haga clic en sus 2 extremos (en la puerta)", 10, 30, 0.8, (0, 165, 255))
            cv2.imshow(VENTANA, vista)
            tecla = cv2.waitKey(30) & 0xFF
            if len(clics) == 2:
                try:
                    if contador is None:
                        contador = ContadorLinea(clics[0], clics[1], False, MARGEN_PX, MIN_FOTOGRAMAS, ENFRIAMIENTO_S)
                    else:
                        contador.definir_linea(clics[0], clics[1], contador.invertir)
                    guardar_linea(contador, ancho_img, alto_img)
                    mensaje, mensaje_hasta = "Linea guardada. Verifique con la flecha cual lado es ENTRADA (tecla i para invertir)", time.time() + 6
                    modo_definir = False
                except ValueError:
                    mensaje, mensaje_hasta = "Los puntos estan muy juntos; intente de nuevo", time.time() + 3
                clics.clear()
            if tecla == ord("q"):
                break
            continue

        # ---------- lectura ----------
        ok, frame = cap.read()
        if not ok:
            if es_video:
                print("Fin del video.")
                break
            fallos += 1
            if fallos >= 30:
                bd.registrar_sistema("error", "La camara dejo de entregar imagen; se cierra el contador", id_aula=id_aula)
                print("La camara dejo de entregar imagen.")
                break
            time.sleep(0.1)
            continue
        fallos = 0
        frame_actual = frame
        n_frame += 1
        ahora = (n_frame / fps_fuente) if es_video else time.time()

        # ---------- deteccion + seguimiento ----------
        t0 = time.time()
        resultado = modelo.track(frame, persist=True, classes=[0], conf=CONFIANZA,
                                 imgsz=TAM_IMAGEN, tracker=TRACKER, verbose=False)[0]
        cajas, ids = [], []
        if resultado.boxes is not None and resultado.boxes.id is not None:
            cajas = resultado.boxes.xyxy.cpu().numpy().tolist()
            ids = resultado.boxes.id.int().cpu().tolist()

        # ---------- filtro de tamano/forma + conteo ----------
        validas, descartadas = [], []
        for caja, id_p in zip(cajas, ids):
            motivo = motivo_descarte(caja, ancho_img, alto_img)
            if motivo:
                descartadas.append((caja, motivo))
                continue  # no parece una persona: no se cuenta
            validas.append((caja, id_p))
            x1, y1, x2, y2 = caja
            centro = ((x1 + x2) / 2, (y1 + y2) / 2)
            evento = contador.actualizar(id_p, centro, ahora)
            if evento:
                ruta_foto = guardar_foto(frame, cajas, caja, evento, contador) if fotos_activas else None
                bd.registrar_evento(id_aula, evento, ruta_foto=ruta_foto)
                aforo = bd.aforo_actual(id_aula)
                mensaje = "ENTRADA  +1" if evento == "entrada" else "SALIDA  -1"
                mensaje_hasta = time.time() + 2
        if n_frame % 100 == 0:
            contador.limpiar(ahora)

        # ---------- bitacora ----------
        dt = time.time() - t0
        fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt
        if time.time() - ultima_bitacora >= INTERVALO_BITACORA_S:
            bd.registrar_sistema("info", "Funcionando", fps=round(fps, 1), id_aula=id_aula)
            ultima_bitacora = time.time()

        # ---------- dibujo ----------
        vista = frame.copy()
        dibujar_linea(vista, contador)
        for (x1, y1, x2, y2), id_p in validas:
            cv2.rectangle(vista, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
            cv2.putText(vista, f"ID {id_p}", (int(x1), max(int(y1) - 6, 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
        if mostrar_descartadas:
            for (x1, y1, x2, y2), motivo in descartadas:
                cv2.rectangle(vista, (int(x1), int(y1)), (int(x2), int(y2)), (150, 150, 150), 1)
                cv2.putText(vista, f"descartada: {motivo}", (int(x1), max(int(y1) - 6, 16)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        color_aforo = (0, 0, 255) if aforo >= CAPACIDAD else (255, 255, 255)
        texto(vista, f"Aforo: {aforo} / {CAPACIDAD}", 10, 34, 1.0, color_aforo, 2)
        texto(vista, f"Esta sesion  entradas: {contador.entradas}   salidas: {contador.salidas}", 10, 70)
        texto(vista, f"{fps:.0f} FPS | fotos: {'ON' if fotos_activas else 'OFF'}"
                     + (" | MODO PRUEBA" if es_video else ""), 10, 102, 0.6)
        if time.time() < mensaje_hasta:
            texto(vista, mensaje, 10, alto_img - 20, 0.9, (0, 255, 255))
        cv2.imshow(VENTANA, vista)

        # ---------- teclas ----------
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            break
        elif tecla == ord("l"):
            modo_definir = True
            clics.clear()
        elif tecla == ord("i"):
            contador.definir_linea(contador.p1, contador.p2, not contador.invertir)
            guardar_linea(contador, ancho_img, alto_img)
            mensaje, mensaje_hasta = "Sentido invertido", time.time() + 2
        elif tecla == ord("d"):
            mostrar_descartadas = not mostrar_descartadas
        elif tecla == ord("f"):
            fotos_activas = not fotos_activas
            mensaje, mensaje_hasta = f"Fotos {'ACTIVADAS' if fotos_activas else 'DESACTIVADAS'}", time.time() + 2
        elif tecla == ord("r"):
            if time.time() < confirmar_reinicio_hasta:
                bd.reiniciar_aforo(id_aula, 0)
                aforo = 0
                mensaje, mensaje_hasta = "Aforo reiniciado a 0 (el historial se conserva)", time.time() + 3
                confirmar_reinicio_hasta = 0.0
            else:
                confirmar_reinicio_hasta = time.time() + 4
                mensaje, mensaje_hasta = "Pulse r otra vez (en 4 s) para confirmar el reinicio del aforo", time.time() + 4

    # ---------- cierre ----------
    cap.release()
    cv2.destroyAllWindows()
    if contador is not None:
        resumen = f"entradas={contador.entradas}, salidas={contador.salidas}, aforo={bd.aforo_actual(id_aula)}"
        bd.registrar_sistema("info", f"Contador detenido ({resumen})", id_aula=id_aula)
        print(f"\nResumen de esta sesion: {resumen}")
        print(f"Datos guardados en: {Path(ruta_bd).resolve()}")
        if es_video:
            print("Compare con el conteo real del clip en videos_prueba\\conteo_real.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())