"""
Paso 4: seguimiento de personas con YOLO + ByteTrack.

Uso:
    python seguir_personas.py                            # webcam (INDICE_CAMARA)
    python seguir_personas.py 1                          # webcam con el indice 1
    python seguir_personas.py videos_prueba\\clip_01.mp4     # un video grabado

Teclas en la ventana:
    q -> salir
    f -> pantalla completa / ventana
    z -> marcar una zona a ignorar (estatua, poster...) | u -> borrar zonas
    h -> mapa de calor | v -> modo foco | m -> vista cenital | e -> efectos on/off
    c -> iniciar / terminar una clase (mide el tiempo de cada persona en camara)
    n -> olvidar la ropa de las personas (los IDs NO se reutilizan)
    x -> (dos veces seguidas) borrar todo y volver al ID 1
    s -> guardar una captura (seguimiento_01.jpg, ...)

Que observar:
    - Cada persona recibe un ID y lo conserva mientras se mueve.
    - "IDs unicos vistos" no deberia superar mucho el numero real de personas.
      Si crece de mas, el seguimiento esta perdiendo la identidad (cambios de ID).
"""
import os

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"  # oculta los avisos "WARN" de OpenCV

# ---- COMO SE INICIA ESTE PROGRAMA (python seguir_personas.py):
# ----   "web"     : abre solo la pagina web (formulario "Registrar clase": docente, asignatura, horario) en el
# ----               navegador y arranca la camara; todo con UN solo comando, sin segunda terminal.
# ----   "ventana" : abre primero una ventana tkinter con el mismo formulario; su boton abre la camara.
# ----   "directo" : arranca la camara sin formulario.
# ---- Tambien: python seguir_personas.py --directo  (sin formulario)   |   python seguir_personas.py --ventana
MODO_INICIO = "web"
_args_cli = __import__("sys").argv
if "--directo" in _args_cli:
    MODO_INICIO = "directo"
elif "--ventana" in _args_cli:
    MODO_INICIO = "ventana"
if MODO_INICIO == "ventana" and not os.environ.get("CONTEO_DESDE_LANZADOR"):
    try:
        import lanzador
        if lanzador.tk is not None:
            lanzador.Aplicacion().correr()
            raise SystemExit(0)
        print("[inicio] Este Python no tiene tkinter: se abre la camara sin la ventana de registro.")
    except ImportError as _e:
        print(f"[inicio] No se pudo abrir la ventana de registro ({_e}): se abre la camara directamente.")

import json
import sqlite3
import sys
import time
import platform
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from datetime import datetime

import efectos_visuales as fx
from base_datos import BaseDatos
from reid_apariencia import ReIdentificador
from reid_rostros import Rostros

# ---------- Parametros (se pueden ajustar) ----------
INDICE_CAMARA = 0            # indice de la C270 (el mismo de probar_camara.py)
ANCHO, ALTO = 1280, 720      # resolucion solicitada a la webcam
MODELO = "yolo11n.pt"        # variante "nano"
CONFIANZA = 0.50             # umbral minimo de deteccion
TAM_IMAGEN = 640             # tamano de entrada del modelo
TRACKER = "bytetrack.yaml"   # algoritmo de seguimiento (viene con Ultralytics)
LARGO_ESTELA = 40            # cuantos puntos de la trayectoria se dibujan
OLVIDAR_TRAS = 150           # fotogramas sin ver un ID antes de borrar su estela
USAR_REID = True             # reconocer por la ropa a quien ya se vio (mantiene su mismo numero)
REID_UMBRAL = 0.80           # similitud minima (0 a 1). Mas alto = mas estricto, menos confusiones
REID_MEMORIA_S = 4 * 3600    # segundos que se recuerda a alguien (4 h = una jornada de clase)
USAR_ROSTROS = True          # reconocer tambien por el ROSTRO (guarda solo una huella de 128 numeros, no fotos de caras)
REID_DEPURAR = True          # imprime en la terminal por que decide cada numero (para ajustar)
CAPTURA_CADA_S = 30 * 60     # captura periodica de la camara (30 minutos); 0 = desactivada
DESENFOCAR_CABEZAS = True    # la imagen guardada lleva las cabezas pixeladas (privacidad)
CARPETA_CAPTURAS = "capturas_periodicas"
ANIMACION_S = 4.0            # segundos que se muestra la animacion de "captura tomada" en pantalla
DIAS_CONSERVAR = 30          # las capturas mas viejas se borran solas
BD_CAPTURAS = "conteo.db"    # base de datos donde se registran (fecha, hora, ruta, personas)
AULA_NOMBRE = "Sala de computo 1"
GUARDAR_PERSONAS = True      # guarda los IDs en la base de datos entre ejecuciones (solo con webcam)
NOMBRE_CLASE = "Clase"       # nombre base de las clases (se le agrega la fecha y la hora)
GUARDAR_CADA_S = 10          # cada cuantos segundos se guarda el avance en la base de datos
PANEL_ANCHO = 360            # ancho del panel de la derecha (presentes y tiempos)
PANTALLA_COMPLETA = True      # abre en pantalla completa (tecla f para alternar)
AUSENTE_TRAS_S = 3           # una persona cuenta como 'salio' si no se ve durante estos segundos
PANEL_AFUERA = True          # True: el panel va al lado del video (la ventana es mas ancha); False: encima del video
EFECTOS = True               # efectos graficos (resplandor, vineta, pulsos...); tecla e para activar/desactivar
ARCHIVO_ZONAS = "zonas_ignorar.json"   # zonas donde se ignoran detecciones (por ejemplo una estatua); tecla z para marcarlas
SALTO_ESTELA_FRAC = 0.2      # si un ID "salta" mas de esta fraccion del ancho entre dos fotogramas, se corta su estela
CAPACIDAD = 30               # aforo del salon (llena el medidor circular del panel)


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


def color_de(id_persona):
    """Un color fijo y bien visible para cada ID."""
    return (50 + (id_persona * 67) % 200,
            50 + (id_persona * 131) % 200,
            50 + (id_persona * 29) % 200)


def etiqueta(img, texto, x, y):
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), base = cv2.getTextSize(texto, fuente, 0.7, 2)
    cv2.rectangle(img, (x, y - h - base), (x + w + 8, y + base), (0, 0, 0), -1)
    cv2.putText(img, texto, (x + 4, y), fuente, 0.7, (255, 255, 255), 2)


# ---------- Fuente de video ----------
_posicionales = [a for a in sys.argv[1:] if not a.startswith("--")]
fuente = _posicionales[0] if _posicionales else str(INDICE_CAMARA)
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
print(f"Cargando el modelo {MODELO}...")
modelo = YOLO(MODELO)
print(f"Modelo listo. Fuente: {descripcion}. Teclas: q salir | s captura")

estelas = defaultdict(lambda: deque(maxlen=LARGO_ESTELA))  # ID -> ultimos centros
ultima_vez = {}          # ID -> ultimo fotograma en que se vio
ids_vistos = set()       # todos los IDs que han aparecido

# El seguimiento reparte IDs internos que crecen sin orden (117, 5, 300...) y cambia de ID cuando
# pierde a alguien. ReIdentificador los traduce a numeros 1, 2, 3... y, si una persona reaparece,
# le devuelve su mismo numero comparando los colores de su ropa (solo en memoria, sin guardar imagenes).
reid = ReIdentificador(umbral=REID_UMBRAL, memoria_s=REID_MEMORIA_S,
                       rostros=Rostros(os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelos")) if USAR_ROSTROS else None)
reid.depurar = REID_DEPURAR
reid.log_ruta = "reid_log.txt" if REID_DEPURAR else None   # el mismo texto de la terminal, en un archivo
mapa_ids = {}            # solo se usa con USAR_REID = False


def numero_visible(id_interno):
    if id_interno not in mapa_ids:
        mapa_ids[id_interno] = len(mapa_ids) + 1
    return mapa_ids[id_interno]


es_camara = fuente.isdigit()
fps_video = (cap.get(cv2.CAP_PROP_FPS) or 30.0) if not es_camara else 30.0

# ---------- Base de datos (solo con webcam; con videos de prueba no se guarda nada) ----------

# ---------------- pagina web automatica (formulario "Registrar clase") ----------------
WEB_PUERTO = 8000


def iniciar_web():
    """Arranca servidor_web.py en segundo plano y abre el navegador en el formulario. Se cierra con este programa."""
    import atexit
    import socket
    import subprocess
    import threading
    import webbrowser
    url = f"http://localhost:{WEB_PUERTO}/#reg"
    with socket.socket() as sck:
        sck.settimeout(0.5)
        ya_activo = sck.connect_ex(("127.0.0.1", WEB_PUERTO)) == 0
    if not ya_activo:
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "servidor_web.py")
        if not os.path.exists(script):
            print("[web] No se encontro servidor_web.py: se sigue sin pagina web.")
            return
        try:
            proc = subprocess.Popen([sys.executable, script, "--bd", os.path.abspath(BD_CAPTURAS), "--puerto", str(WEB_PUERTO)],
                                    cwd=os.path.dirname(script))
        except OSError as e:
            print(f"[web] No se pudo iniciar la pagina web: {e}")
            return
        atexit.register(lambda: proc.poll() is None and proc.terminate())
        print(f"[web] Pagina web iniciada en {url}")
    else:
        print(f"[web] La pagina web ya estaba abierta en {url}")
    threading.Timer(2.0, lambda: webbrowser.open(url)).start()


if MODO_INICIO == "web" and not os.environ.get("CONTEO_DESDE_LANZADOR"):
    iniciar_web()

bd = None
id_aula = None
if es_camara:
    bd = BaseDatos(BD_CAPTURAS)
    id_aula = bd.obtener_o_crear_aula(AULA_NOMBRE, CAPACIDAD)
    if bd.cerrar_clases_abiertas(id_aula):
        print("Habia una clase que quedo abierta (el programa se cerro mal); se cerro con su ultima hora.")
guardar_ids = USAR_REID and GUARDAR_PERSONAS and bd is not None
if guardar_ids:
    texto_guardado = bd.cargar_estado_reid(id_aula)
    if texto_guardado:
        try:
            n_cargadas = reid.importar(json.loads(texto_guardado), time.time())
        except ValueError:
            n_cargadas = 0
        if n_cargadas:
            print(f"Se cargaron {n_cargadas} personas de la base de datos; si vuelven conservan su ID. "
                  f"(tecla n = empezar de cero)")
if bd is not None and USAR_REID:
    # Un numero ya asignado nunca se vuelve a repartir, aunque se haya olvidado su ropa.
    try:
        reid.siguiente = max(reid.siguiente, bd.max_id_persona(id_aula) + 1)
    except sqlite3.Error:
        pass
ultimo_guardado = time.time()
ultimo_t = {}                # ID -> ultima vez (segundos) que se vio
por_registrar = set()        # IDs vistos que aun no se anotan en la tabla persona


def guardar_avance():
    """Guarda en la base de datos: personas, memoria de reconocimiento y avance de la clase."""
    if bd is None:
        return
    try:
        if por_registrar:
            bd.registrar_personas_vistas(id_aula, sorted(por_registrar))
            por_registrar.clear()
        if guardar_ids:
            bd.guardar_estado_reid(id_aula, json.dumps(reid.exportar()))
        if clase_actual:
            bd.actualizar_clase(clase_actual["id"], clase_actual["max"],
                                {i: (clase_actual["seg"][i], clase_actual["prim"][i], clase_actual["ult"][i])
                                 for i in clase_actual["seg"]})
    except sqlite3.Error as e:
        print(f"[aviso] no se pudo guardar en la base de datos: {e}")


# ---------- Clases ----------
clase_actual = None   # {"id", "nombre", "t0", "seg": {id: s}, "prim": {id: hora}, "ult": {id: hora}, "max"}


def hms(segundos):
    s = int(segundos)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def alternar_clase(nombre_dado=None, prog=None):
    """Tecla c: inicia la clase si no hay una en curso, o la termina.
    prog: datos de una clase programada en la pagina web (id, docente, asignatura, hora_inicio, hora_fin)."""
    global clase_actual
    if bd is None:
        print("Las clases solo se registran con la webcam (no con videos de prueba).")
        return
    if clase_actual is None:
        if prog:
            nombre = nombre_dado or f"{prog['asignatura']} - {prog['docente']}"
        else:
            nombre = nombre_dado or f"{NOMBRE_CLASE} {datetime.now():%Y-%m-%d %H:%M}"
        try:
            if prog:
                fecha_hoy = datetime.now().strftime("%Y-%m-%d")
                id_clase = bd.iniciar_clase(id_aula, nombre, docente=prog["docente"], asignatura=prog["asignatura"],
                                            prog_inicio=f"{fecha_hoy} {prog['hora_inicio']}",
                                            prog_fin=f"{fecha_hoy} {prog['hora_fin']}", id_programacion=prog["id"])
                bd.marcar_programacion(prog["id"], "en_curso", id_clase)
            else:
                id_clase = bd.iniciar_clase(id_aula, nombre)
        except sqlite3.Error as e:
            print(f"[aviso] no se pudo iniciar la clase: {e}")
            return
        calor.reiniciar()                                  # el mapa de calor es de esta clase
        clase_actual = {"id": id_clase, "nombre": nombre, "t0": time.time(),
                        "seg": {}, "prim": {}, "ult": {}, "max": 0, "prog": prog,
                        "docente": prog["docente"] if prog else None,
                        "asignatura": prog["asignatura"] if prog else None,
                        "fin_prog": datetime.strptime(f"{datetime.now():%Y-%m-%d} {prog['hora_fin']}", "%Y-%m-%d %H:%M")
                                    if prog else None}
        print(f"[clase] INICIADA: {nombre} (id {id_clase})"
              + (f" | horario {prog['hora_inicio']}-{prog['hora_fin']}: terminara sola" if prog else ". Pulse c para terminarla."))
    else:
        guardar_avance()
        try:
            bd.cerrar_clase(clase_actual["id"])
            if clase_actual.get("prog"):
                bd.marcar_programacion(clase_actual["prog"]["id"], "finalizada")
            ahora_dt = datetime.now()   # el horario que siga vigente se da por cumplido: la clase no se reinicia sola
            bd.cerrar_programaciones_vigentes(id_aula, ahora_dt.strftime("%Y-%m-%d"), ahora_dt.strftime("%H:%M"))
        except sqlite3.Error as e:
            print(f"[aviso] no se pudo cerrar la clase: {e}")
        c = clase_actual
        print(f"[clase] TERMINADA: {c['nombre']} | duracion {hms(time.time() - c['t0'])} | "
              f"personas {len(c['seg'])} | maximo a la vez {c['max']}")
        clase_actual = None


VENTANA = "Seguimiento de personas (YOLO + ByteTrack)"


def tamano_pantalla():
    """Resolucion real de la pantalla (si no se puede saber, 1920x1080)."""
    try:
        if platform.system() == "Windows":
            import ctypes
            try:
                ctypes.windll.user32.SetProcessDPIAware()       # pixeles reales, sin el escalado de Windows
            except Exception:
                pass
            return ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
        import tkinter
        raiz = tkinter.Tk()
        raiz.withdraw()
        medidas = raiz.winfo_screenwidth(), raiz.winfo_screenheight()
        raiz.destroy()
        return medidas
    except Exception:
        return 1920, 1080


PANTALLA_W, PANTALLA_H = tamano_pantalla()
pantalla_completa = PANTALLA_COMPLETA
cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL)
if pantalla_completa:
    cv2.setWindowProperty(VENTANA, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def ajustar_a_pantalla(img):
    """Agranda la imagen para llenar la pantalla sin deformarla (franjas negras si hace falta)."""
    alto, ancho = img.shape[:2]
    k = min(PANTALLA_W / ancho, PANTALLA_H / alto)
    nuevo = cv2.resize(img, (int(ancho * k), int(alto * k)),
                       interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    dx, dy = PANTALLA_W - nuevo.shape[1], PANTALLA_H - nuevo.shape[0]
    return cv2.copyMakeBorder(nuevo, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


# ---------- Estilo visual ----------
FUENTE = cv2.FONT_HERSHEY_SIMPLEX
FUENTE_G = cv2.FONT_HERSHEY_DUPLEX
AA = cv2.LINE_AA
C_FONDO = (24, 20, 18)
C_TARJETA = (48, 42, 38)
C_ACENTO = (235, 200, 60)      # azul cian
C_TEXTO = (245, 245, 245)
C_SUAVE = (160, 155, 150)
C_VERDE = (120, 225, 110)
C_AMBAR = (0, 190, 255)
C_ROJO = (80, 80, 245)


def vidrio(img, x1, y1, x2, y2, color=C_FONDO, alpha=0.8):
    """Rectangulo semitransparente (solo mezcla la zona, no toda la imagen)."""
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    cv2.addWeighted(np.full_like(roi, color), alpha, roi, 1 - alpha, 0, roi)


def redondeado(img, x1, y1, x2, y2, color, r=10):
    """Rectangulo con esquinas redondeadas, relleno."""
    r = max(1, min(r, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, AA)


def texto(img, s, x, y, escala=0.6, color=C_TEXTO, grosor=1, fuente=FUENTE, centrado=False):
    if centrado:
        (w, _), _ = cv2.getTextSize(s, fuente, escala, grosor)
        x -= w // 2
    cv2.putText(img, s, (int(x), int(y)), fuente, escala, color, grosor, AA)


def esquinas(img, x1, y1, x2, y2, color, grosor=3):
    """Caja con solo las cuatro esquinas marcadas (estilo 'visor')."""
    L = max(10, int(min(x2 - x1, y2 - y1) * 0.16))
    for (ax, ay, sx, sy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (ax, ay), (ax + sx * L, ay), color, grosor, AA)
        cv2.line(img, (ax, ay), (ax, ay + sy * L), color, grosor, AA)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, AA)


def color_aforo(presentes):
    r = presentes / CAPACIDAD if CAPACIDAD else 0
    return C_VERDE if r < 0.7 else C_AMBAR if r < 0.9 else C_ROJO


def dibujar_persona(frame, caja, id_p, segundos=None, capa=None):
    x1, y1, x2, y2 = (int(v) for v in caja)
    if id_p is None:                                        # persona nueva: se espera unos fotogramas
        esquinas(frame, x1, y1, x2, y2, (170, 170, 170), 2)
        vidrio(frame, x1, y1 - 26, x1 + 118, y1, (60, 60, 60), 0.8)
        texto(frame, "analizando...", x1 + 6, y1 - 8, 0.5, C_TEXTO)
        return
    color = color_de(id_p)
    esquinas(capa if capa is not None else frame, x1, y1, x2, y2, color, 3)   # en la capa de resplandor si hay
    etiqueta_txt = f"ID {id_p}" + (f"  {hms(segundos)}" if segundos is not None else "")
    (w, h), _ = cv2.getTextSize(etiqueta_txt, FUENTE, 0.62, 2)
    ya = max(y1 - 6, h + 12)
    redondeado(frame, x1, ya - h - 10, x1 + w + 16, ya + 4, color, 6)
    luminosidad = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    texto(frame, etiqueta_txt, x1 + 8, ya - 3, 0.62, (20, 20, 20) if luminosidad > 140 else (255, 255, 255), 2)


def dibujar_panel(frame, visibles):
    """Panel de la derecha: medidor de aforo, clase en curso y tiempo de cada ID en camara."""
    alto, ancho = frame.shape[:2]
    ancho_p = min(PANEL_ANCHO, ancho // 2)
    x0 = ancho - ancho_p
    fx.degradado(frame, x0, 0, ancho, alto)
    cv2.line(frame, (x0, 0), (x0, alto), C_ACENTO, 2, AA)
    x = x0 + 18
    n = len(visibles)
    col = color_aforo(n)

    # --- encabezado
    texto(frame, "AFORO EN VIVO", x, 30, 0.62, C_ACENTO, 2)
    texto(frame, AULA_NOMBRE[:32], x, 52, 0.45, C_SUAVE)

    # --- medidor circular
    cx, cy, rad = x + 62, 126, 52
    cv2.ellipse(frame, (cx, cy), (rad, rad), 0, 0, 360, (70, 66, 62), 9, AA)
    frac = min(1.0, n_suave / CAPACIDAD) if CAPACIDAD else 0
    if frac > 0:
        cv2.ellipse(frame, (cx, cy), (rad, rad), 0, -90, -90 + 360 * frac, col, 9, AA)
    texto(frame, str(n), cx, cy + 14, 1.6, col, 3, FUENTE_G, centrado=True)
    texto(frame, "presentes", cx, cy + 36, 0.4, C_SUAVE, centrado=True)
    xs = x + 140
    pct = int(100 * n / CAPACIDAD) if CAPACIDAD else 0
    texto(frame, "OCUPACION", xs, 96, 0.45, C_SUAVE)
    texto(frame, f"{pct}%  de {CAPACIDAD}", xs, 122, 0.7, col, 2)
    texto(frame, f"IDs unicos: {len(ids_vistos)}", xs, 150, 0.5, C_TEXTO)
    texto(frame, f"Reconocidos: {reid.recuperados if USAR_REID else 0}", xs, 172, 0.5, C_TEXTO)

    # --- tarjeta de la clase
    ty = 200
    redondeado(frame, x - 6, ty, ancho - 12, ty + 98, C_TARJETA, 12)
    if clase_actual:
        if int(time.time() * 2) % 2 == 0:                      # punto que parpadea, como una grabacion
            cv2.circle(frame, (x + 8, ty + 20), 7, C_ROJO, -1, AA)
        texto(frame, "CLASE EN CURSO", x + 24, ty + 26, 0.55, C_ROJO, 2)
        texto(frame, hms(time.time() - clase_actual["t0"]), ancho - 24 - 118, ty + 26, 0.62, C_AMBAR, 2)
        texto(frame, clase_actual["nombre"][:30], x, ty + 50, 0.48, C_TEXTO)
        texto(frame, f"En clase ahora: {n}", x, ty + 72, 0.55, col, 2)
        texto(frame, f"Maximo a la vez: {clase_actual['max']}   Total vistos: {len(clase_actual['seg'])}",
              x, ty + 91, 0.42, C_SUAVE)
    else:
        texto(frame, "SIN CLASE EN CURSO", x, ty + 28, 0.55, C_SUAVE, 2)
        texto(frame, "Pulse C para iniciar y medir", x, ty + 52, 0.48, C_AMBAR)
        texto(frame, "el tiempo de cada persona", x, ty + 70, 0.45, C_SUAVE)

    # --- lista de personas
    sy = ty + 114
    texto(frame, "OCUPACION - ULTIMOS 5 MIN", x, sy, 0.42, C_SUAVE)
    fx.curva(frame, x, sy + 8, ancho_p - 36, 54, list(historial_ocupacion),
             max(4, max(historial_ocupacion, default=0)), col)
    ly = sy + 88
    texto(frame, "TIEMPO EN CAMARA" if clase_actual else "VISIBLES AHORA", x, ly, 0.5, C_ACENTO, 1)
    cv2.line(frame, (x, ly + 8), (ancho - 18, ly + 8), (80, 76, 72), 1)
    ids_lista = sorted(clase_actual["seg"]) if clase_actual else list(visibles)
    fila = 40
    max_filas = max(0, (alto - ly - 44) // fila)
    mostrar = ids_lista[:max_filas]
    mayor = max([clase_actual["seg"][i] for i in mostrar], default=1) if clase_actual else 1
    y = ly + 26
    for i in mostrar:
        visible = i in visibles
        c = color_de(i)
        cv2.circle(frame, (x + 14, y + 6), 14, c if visible else (90, 88, 86), -1, AA)
        texto(frame, str(i), x + 14, y + 12, 0.5, (20, 20, 20) if visible else (210, 210, 210), 2, centrado=True)
        if clase_actual:
            seg = clase_actual["seg"][i]
            texto(frame, hms(seg), x + 40, y + 8, 0.6, C_TEXTO if visible else C_SUAVE, 1)
            largo = ancho_p - 150
            cv2.rectangle(frame, (x + 40, y + 16), (x + 40 + largo, y + 21), (70, 66, 62), -1)
            cv2.rectangle(frame, (x + 40, y + 16), (x + 40 + max(2, int(largo * seg / max(mayor, 1))), y + 21),
                          c if visible else (120, 118, 116), -1)
        else:
            texto(frame, "en camara", x + 40, y + 10, 0.55, C_TEXTO)
        estado = "EN CAMARA" if visible else "fuera"
        texto(frame, estado, ancho - 18 - 78, y + 10, 0.4, C_VERDE if visible else C_SUAVE)
        y += fila
    if len(ids_lista) > len(mostrar):
        texto(frame, f"+{len(ids_lista) - len(mostrar)} personas mas", x, y + 6, 0.45, C_SUAVE)

    # --- teclas
    texto(frame, "C clase  F pantalla  N olvidar  X reiniciar", x, alto - 30, 0.4, C_SUAVE)
    texto(frame, "H calor  V foco  E efectos  M mapa  Q salir", x, alto - 12, 0.4, C_SUAVE)


def dibujar_barras(frame, en_pantalla):
    """Esquina superior izquierda (estado) e inferior izquierda (proxima captura)."""
    alto = frame.shape[0]
    vidrio(frame, 12, 12, 262, 50, C_FONDO, 0.75)
    cv2.circle(frame, (30, 31), 6, C_VERDE, -1, AA)
    texto(frame, "EN VIVO", 44, 37, 0.55, C_TEXTO, 2)
    texto(frame, f"{fps:.0f} FPS", 170, 37, 0.5, C_SUAVE)
    if captura_activa:
        falta = max(0, int(proxima_captura - time.time()))
        vidrio(frame, 12, alto - 46, 400, alto - 12, C_FONDO, 0.75)
        texto(frame, f"Proxima captura en {falta // 60:02d}:{falta % 60:02d}", 24, alto - 24, 0.55, C_TEXTO, 1)
        texto(frame, f"ultima {ultima_captura}", 270, alto - 24, 0.45, C_SUAVE)


# ---------- Capturas periodicas ----------
captura_activa = CAPTURA_CADA_S > 0 and bd is not None
if captura_activa:
    for ruta_vieja in bd.borrar_capturas_viejas(DIAS_CONSERVAR):
        try:
            Path(ruta_vieja).unlink()
        except OSError:
            pass
    ultima_captura = "--:--:--"
    proxima_captura = time.time() + 5     # la primera, 5 s despues de abrir; luego cada CAPTURA_CADA_S


anim = None   # animacion en curso: {"inicio", "mini", "hora"}


def dibujar_animacion(frame):
    """Destello blanco + miniatura de la captura que entra por la izquierda y se desvanece."""
    global anim
    if anim is None:
        return
    t = time.time() - anim["inicio"]
    if t >= ANIMACION_S:
        anim = None
        return
    alto, ancho = frame.shape[:2]
    if t < 0.35:                                         # destello, como el de una camara
        k = 0.7 * (1 - t / 0.35)
        cv2.addWeighted(np.full_like(frame, 255), k, frame, 1 - k, 0, frame)
    mini = anim["mini"]
    mh, mw = mini.shape[:2]
    if mh + 130 > alto or mw + 40 > ancho // 2:          # ventana muy pequena: no se dibuja
        return
    entrada = min(1.0, t / 0.4)                          # desliza de izquierda a derecha
    entrada = 1 - (1 - entrada) ** 3
    pad = mw + 40
    x = int(-pad + (pad + 18) * entrada) + pad           # coordenada en el lienzo ensanchado
    y = alto - mh - 70
    opacidad = 1.0 if t < ANIMACION_S - 0.6 else max(0.0, (ANIMACION_S - t) / 0.6)
    capa = cv2.copyMakeBorder(frame, 0, 0, pad, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    redondeado(capa, x - 8, y - 40, x + mw + 8, y + mh + 8, (255, 255, 255), 8)
    capa[y:y + mh, x:x + mw] = mini
    texto(capa, "CAPTURA GUARDADA", x, y - 14, 0.6, (0, 140, 0), 2)
    texto(capa, anim["hora"], x + 6, y + mh - 10, 0.6, (255, 255, 255), 2)
    cv2.addWeighted(capa[:, pad:], opacidad, frame, 1 - opacidad, 0, frame)


def guardar_captura(img_limpia, cajas, ids, ids_internos, ahora):
    """Guarda la imagen (cabezas pixeladas), la registra en la base y refuerza a las personas."""
    reforzadas = reid.reforzar(img_limpia, cajas, ids_internos, ahora) if USAR_REID else 0
    img = img_limpia.copy()
    if DESENFOCAR_CABEZAS:
        for x1, y1, x2, y2 in cajas:
            x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), int(x2), int(y2)
            y2 = min(img.shape[0], y1 + max(int((y2 - y1) * 0.28), 24))
            if x2 - x1 >= 4 and y2 - y1 >= 4:
                zona = img[y1:y2, x1:x2]
                chica = cv2.resize(zona, (max(1, zona.shape[1] // 12), max(1, zona.shape[0] // 12)))
                img[y1:y2, x1:x2] = cv2.resize(chica, (zona.shape[1], zona.shape[0]),
                                               interpolation=cv2.INTER_NEAREST)
    for (x1, y1, x2, y2), id_p in zip(cajas, ids):
        if id_p is not None:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color_de(id_p), 2)
            cv2.putText(img, f"ID {id_p}", (int(x1), max(int(y1) - 8, 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_de(id_p), 2)
    fecha = datetime.now()
    etiqueta(img, fecha.strftime("%Y-%m-%d %H:%M:%S"), 10, 30)
    carpeta = Path(CARPETA_CAPTURAS) / fecha.strftime("%Y-%m-%d")
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"{fecha.strftime('%H%M%S')}.jpg"
    cv2.imwrite(str(ruta), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    visibles = sorted({i for i in ids if i is not None})
    bd.registrar_captura(id_aula, ruta, len(visibles), visibles,
                         id_clase=clase_actual["id"] if clase_actual else None)
    global ultima_captura, anim
    ancho_mini = min(320, img.shape[1] // 3)
    anim = {"inicio": time.time(), "hora": fecha.strftime("%H:%M:%S"),
            "mini": cv2.resize(img, (ancho_mini, int(img.shape[0] * ancho_mini / img.shape[1])))}
    ultima_captura = fecha.strftime("%H:%M:%S")
    print(f"[captura] {fecha:%H:%M:%S} guardada: {ruta} | personas: {len(visibles)} | reforzadas: {reforzadas}")


n_frame = 0
fps = 0.0
t_prev = time.time()
ultimo_x = 0.0
t_web = 0.0                  # ultima vez que se publico el estado para la pagina web
t_muestra = 0.0              # ultima muestra de ocupacion guardada
try:
    with open(ARCHIVO_ZONAS, encoding="utf-8") as f_zonas:
        zonas_ignorar = [tuple(z) for z in json.load(f_zonas)]    # rectangulos normalizados (0 a 1)
except (OSError, ValueError):
    zonas_ignorar = []


def en_zona_ignorada(caja, ancho, alto):
    cx, cy = (caja[0] + caja[2]) / 2 / ancho, (caja[1] + caja[3]) / 2 / alto
    return any(z[0] <= cx <= z[2] and z[1] <= cy <= z[3] for z in zonas_ignorar)


def guardar_zonas():
    try:
        with open(ARCHIVO_ZONAS, "w", encoding="utf-8") as f_zonas:
            json.dump(zonas_ignorar, f_zonas)
    except OSError as e:
        print(f"[aviso] no se pudieron guardar las zonas: {e}")


def marcar_zona(imagen):
    """Tecla z: se congela la imagen y se arrastra un rectangulo sobre lo que se quiere ignorar (Enter para aceptar)."""
    titulo = "Arrastre un rectangulo sobre lo que NO es una persona y pulse Enter (c cancela)"
    x, y, w, h = cv2.selectROI(titulo, imagen, showCrosshair=False)
    cv2.destroyWindow(titulo)
    if w > 5 and h > 5:
        alto_i, ancho_i = imagen.shape[:2]
        zonas_ignorar.append((x / ancho_i, y / alto_i, (x + w) / ancho_i, (y + h) / alto_i))
        guardar_zonas()
        print(f"Zona ignorada agregada ({len(zonas_ignorar)} en total). Tecla u las borra todas.")
pulsos = fx.Pulsos()                 # anillos animados cuando aparece alguien
calor = fx.MapaCalor()               # mapa de calor de posiciones (tecla h)
mostrar_calor, modo_foco, mostrar_mapa, efectos = False, False, True, EFECTOS
historial_ocupacion = deque(maxlen=150)   # una muestra cada 2 s = ultimos 5 minutos
t_hist = 0.0
rastros_mapa = {}
n_suave = 0.0                        # valor del medidor, suavizado para que el arco se anime
capturas = 0

while True:
    ok, frame = cap.read()
    if not ok:
        print("Fin del video o no se pudo leer un fotograma.")
        break
    n_frame += 1
    toca_captura = captura_activa and time.time() >= proxima_captura
    frame_limpio = frame.copy() if toca_captura else None   # antes de dibujar encima

    t0 = time.time()
    # track(): detecta (solo "persona") y asigna IDs. persist=True mantiene
    # la memoria del seguimiento de un fotograma al siguiente.
    resultado = modelo.track(frame, persist=True, classes=[0], conf=CONFIANZA,
                             imgsz=TAM_IMAGEN, tracker=TRACKER, verbose=False)[0]

    en_pantalla = 0
    cajas, ids, ids_internos = [], [], []
    if mostrar_calor:
        calor.dibujar(frame)                           # mapa de calor debajo de todo lo demas
    frame_crudo = frame.copy()                         # imagen sin dibujos (para marcar zonas)
    capa_neon = np.zeros_like(frame) if efectos else None
    puntos_calor = []
    for zx1, zy1, zx2, zy2 in zonas_ignorar:           # zonas ignoradas, en gris tenue
        a1 = (int(zx1 * frame.shape[1]), int(zy1 * frame.shape[0]))
        a2 = (int(zx2 * frame.shape[1]), int(zy2 * frame.shape[0]))
        cv2.rectangle(frame, a1, a2, (110, 110, 110), 1, AA)
        cv2.putText(frame, "zona ignorada", (a1[0] + 4, a1[1] + 16), FUENTE, 0.45, (150, 150, 150), 1, AA)
    if resultado.boxes is not None and resultado.boxes.id is not None:
        cajas = resultado.boxes.xyxy.cpu().numpy()
        ids_internos = resultado.boxes.id.int().cpu().tolist()
        if zonas_ignorar:                                   # se descartan las detecciones dentro de zonas ignoradas
            mantener = [k for k, c in enumerate(cajas) if not en_zona_ignorada(c, frame.shape[1], frame.shape[0])]
            cajas = cajas[mantener]
            ids_internos = [ids_internos[k] for k in mantener]
        if USAR_REID:
            ahora = time.time() if es_camara else n_frame / fps_video
            ids = reid.asignar(frame, cajas, ids_internos, ahora)   # None = aun decidiendo quien es
        else:
            ids = [numero_visible(i) for i in ids_internos]
        en_pantalla = len(ids)
        if toca_captura:
            guardar_captura(frame_limpio, cajas, ids, ids_internos, time.time())
            proxima_captura = time.time() + CAPTURA_CADA_S
            toca_captura = False

        if modo_foco and efectos:
            fx.foco(frame, cajas)                          # fondo oscuro, personas iluminadas
        for (x1, y1, x2, y2), id_p in zip(cajas, ids):
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            if id_p is None:
                dibujar_persona(frame, (x1, y1, x2, y2), None)
                continue
            color = color_de(id_p)
            centro = ((x1 + x2) // 2, (y1 + y2) // 2)

            if id_p not in ids_vistos:
                pulsos.agregar(centro[0], centro[1], color)   # anillo de bienvenida a la persona nueva
            ids_vistos.add(id_p)
            ultima_vez[id_p] = n_frame
            if estelas[id_p] and (abs(estelas[id_p][-1][0] - centro[0]) > SALTO_ESTELA_FRAC * frame.shape[1]
                                  or abs(estelas[id_p][-1][1] - centro[1]) > SALTO_ESTELA_FRAC * frame.shape[0]):
                estelas[id_p].clear()                       # salto brusco: no se dibuja una raya que cruce la escena
            estelas[id_p].append(centro)
            puntos_calor.append(((x1 + x2) / 2, y2))

            if efectos:
                if len(estelas[id_p]) > 1:
                    fx.estela_conica(capa_neon, list(estelas[id_p]), color)
                cv2.circle(capa_neon, centro, 5, color, -1, AA)
            elif len(estelas[id_p]) > 1:
                puntos = np.array(estelas[id_p], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(frame, [puntos], False, color, 2, AA)
                cv2.circle(frame, centro, 5, color, -1, AA)
            dibujar_persona(frame, (x1, y1, x2, y2), id_p,
                            clase_actual["seg"].get(id_p, 0.0) if clase_actual else None, capa_neon)
        calor.sumar(frame.shape, puntos_calor, 0.04)

    if efectos:
        pulsos.dibujar(capa_neon)
        fx.resplandor(frame, capa_neon)                   # halo de luz alrededor de cajas y estelas
        fx.vineta(frame)                                  # bordes mas oscuros

    if toca_captura:                                  # nadie en el cuadro: se guarda igual (0 personas)
        guardar_captura(frame_limpio, [], [], [], time.time())
        proxima_captura = time.time() + CAPTURA_CADA_S

    # limpiar estelas de IDs que hace rato no aparecen
    for id_p in [i for i, f in ultima_vez.items() if n_frame - f > OLVIDAR_TRAS]:
        estelas.pop(id_p, None)
        ultima_vez.pop(id_p, None)

    # ---- quienes estan visibles ahora y su tiempo en camara ----
    visibles = sorted({i for i in ids if i is not None})
    t_ahora = time.time()
    dt_f = min(t_ahora - t_prev, 1.0)
    t_prev = t_ahora
    por_registrar.update(visibles)
    for i in visibles:
        ultimo_t[i] = t_ahora
    # Presentes = los que se vieron hace poco. Al pasar AUSENTE_TRAS_S sin verlos, se restan solos.
    presentes = sorted(i for i, t in ultimo_t.items() if t_ahora - t <= AUSENTE_TRAS_S)
    if clase_actual and visibles:
        hora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for i in visibles:
            clase_actual["seg"][i] = clase_actual["seg"].get(i, 0.0) + dt_f
            clase_actual["prim"].setdefault(i, hora)
            clase_actual["ult"][i] = hora
        clase_actual["max"] = max(clase_actual["max"], len(presentes))

    # ---- pagina web: se publica el estado cada segundo y se atienden sus ordenes (iniciar/terminar clase) ----
    if bd is not None and t_ahora - t_web >= 1.0:
        t_web = t_ahora
        try:
            orden = bd.tomar_comando(id_aula)
            if orden:
                tipo_orden, nombre_orden = orden
                if tipo_orden == "iniciar_clase" and clase_actual is None:
                    alternar_clase(nombre_orden or None)
                elif tipo_orden == "terminar_clase" and clase_actual is not None:
                    alternar_clase()
            # ---- clases programadas desde el formulario de la pagina web ----
            ahora_dt = datetime.now()
            if clase_actual is None:
                vigente = bd.programacion_vigente(id_aula, ahora_dt.strftime("%Y-%m-%d"), ahora_dt.strftime("%H:%M"))
                if vigente:
                    alternar_clase(None, {"id": vigente[0], "docente": vigente[1], "asignatura": vigente[2],
                                          "hora_inicio": vigente[3], "hora_fin": vigente[4]})
            elif clase_actual.get("fin_prog") and ahora_dt >= clase_actual["fin_prog"]:
                print("[clase] Llego la hora de fin programada.")
                alternar_clase()
            if clase_actual:
                lista_web = [{"id": i, "seg": round(clase_actual["seg"][i], 1), "visible": i in presentes}
                             for i in sorted(clase_actual["seg"])]
            else:
                lista_web = [{"id": i, "seg": None, "visible": True} for i in presentes]
            bd.guardar_estado_vivo(
                id_aula, len(presentes), CAPACIDAD, clase_actual["id"] if clase_actual else None,
                json.dumps({"docente": clase_actual["docente"] if clase_actual else None,
                            "asignatura": clase_actual["asignatura"] if clase_actual else None,
                            "personas": lista_web, "fps": round(fps, 1), "unicos": len(ids_vistos),
                            "maximo": clase_actual["max"] if clase_actual else None,
                            "inicio_s": round(time.time() - clase_actual["t0"]) if clase_actual else None}))
            if clase_actual and t_ahora - t_muestra >= 10:
                bd.registrar_muestra(clase_actual["id"], len(presentes))
                t_muestra = t_ahora
        except sqlite3.Error as e:
            print(f"[aviso] no se pudo publicar para la pagina web: {e}")

    dt = time.time() - t0
    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

    n_suave += (len(presentes) - n_suave) * 0.2
    if t_ahora - t_hist >= 2:
        historial_ocupacion.append(len(presentes))
        t_hist = t_ahora
    if mostrar_mapa:
        alto_v, ancho_v = frame.shape[:2]
        gente = [(i, color_de(i), (min(1.0, max(0.0, (c[0] + c[2]) / 2 / ancho_v)), min(1.0, max(0.0, c[3] / alto_v))))
                 for c, i in zip(cajas, ids) if i is not None]
        for k in [k for k in rastros_mapa if k not in presentes]:
            del rastros_mapa[k]
        fx.minimapa(frame, ancho_v - 236, alto_v - 166, 220, 150, gente, rastros_mapa)
    dibujar_barras(frame, en_pantalla)
    if PANEL_AFUERA:                                   # el panel no tapa el video
        frame = cv2.copyMakeBorder(frame, 0, 0, 0, PANEL_ANCHO, cv2.BORDER_CONSTANT, value=C_FONDO)
    dibujar_panel(frame, presentes)
    dibujar_animacion(frame)
    cv2.imshow(VENTANA, ajustar_a_pantalla(frame) if pantalla_completa else frame)

    if bd is not None and time.time() - ultimo_guardado >= GUARDAR_CADA_S:
        guardar_avance()
        ultimo_guardado = time.time()

    tecla = cv2.waitKey(1) & 0xFF
    try:
        if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:   # la cerraron con la X de la ventana
            print("Ventana cerrada: se guarda todo y se sale.")
            break
    except cv2.error:
        pass
    if tecla == ord("f"):
        pantalla_completa = not pantalla_completa
        cv2.setWindowProperty(VENTANA, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if pantalla_completa else cv2.WINDOW_NORMAL)
    if tecla == ord("z"):
        marcar_zona(frame_crudo)
    if tecla == ord("u") and zonas_ignorar:
        zonas_ignorar.clear()
        guardar_zonas()
        print("Se borraron todas las zonas ignoradas.")
    if tecla == ord("h"):
        mostrar_calor = not mostrar_calor
        print("Mapa de calor:", "ACTIVADO" if mostrar_calor else "apagado")
    if tecla == ord("v"):
        modo_foco = not modo_foco
        print("Modo foco:", "ACTIVADO" if modo_foco else "apagado")
    if tecla == ord("m"):
        mostrar_mapa = not mostrar_mapa
    if tecla == ord("e"):
        efectos = not efectos
        print("Efectos graficos:", "ACTIVADOS" if efectos else "apagados (mas FPS)")
    if tecla == ord("c"):
        alternar_clase()
    if tecla == ord("n") and USAR_REID:
        # Olvida como se ve cada persona, pero la numeracion CONTINUA: un ID ya asignado no se reutiliza.
        siguiente, reconocidos = reid.siguiente, reid.recuperados
        reid.olvidar_todo()
        reid.siguiente, reid.recuperados = siguiente, reconocidos
        estelas.clear(); ultima_vez.clear()
        guardar_avance()
        print(f"Se olvido la ropa de las personas. Los IDs continuan desde el {siguiente} (no se reutilizan).")
    if tecla == ord("x") and USAR_REID:
        if time.time() - ultimo_x < 3:                      # hay que pulsarla dos veces seguidas
            reid.olvidar_todo()
            ids_vistos.clear(); estelas.clear(); ultima_vez.clear(); por_registrar.clear(); ultimo_t.clear(); calor.reiniciar()
            if bd is not None:
                try:
                    bd.borrar_estado_reid(id_aula)
                except sqlite3.Error as e:
                    print(f"[aviso] {e}")
            if clase_actual:
                clase_actual["seg"].clear(); clase_actual["prim"].clear(); clase_actual["ult"].clear()
                clase_actual["max"] = 0
            print("BORRADO TOTAL: los IDs vuelven a empezar en 1.")
            ultimo_x = 0
        else:
            ultimo_x = time.time()
            print("Pulse x otra vez en 3 segundos para borrar TODO y volver al ID 1.")
    if tecla == ord("q"):
        break
    if tecla == ord("s"):
        capturas += 1
        nombre = f"seguimiento_{capturas:02d}.jpg"
        cv2.imwrite(nombre, frame)
        print(f"Captura guardada: {nombre}")

if clase_actual:
    alternar_clase()          # cierra la clase que siga abierta
else:
    guardar_avance()
cap.release()
cv2.destroyAllWindows()
print(f"IDs unicos asignados en total: {len(ids_vistos)}")