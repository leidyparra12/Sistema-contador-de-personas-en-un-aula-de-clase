"""
Efectos de computacion grafica para la ventana del sistema (solo dibujo, sin logica de conteo).

Tecnicas usadas (utiles para explicar en el informe):
  - Resplandor ("glow"/bloom): se dibuja en una capa aparte, se reduce, se desenfoca con un filtro
    gaussiano, se amplia y se SUMA a la imagen (mezcla aditiva).
  - Vineta: mascara radial precalculada que oscurece los bordes (iluminacion de camara de cine).
  - Foco ("spotlight"): mascara con las cajas de las personas, suavizada con gaussiano.
  - Mapa de calor: acumulacion de posiciones + desenfoque + mapa de color (TURBO) + mezcla alfa.
  - Degradado vertical, rectangulos translucidos (alfa), antialiasing en todas las lineas.
  - Estelas con ancho y brillo decrecientes, anillos de pulso animados, curva de ocupacion
    con relleno, vista cenital aproximada con cono de vision de la camara.
"""
import time
from collections import deque

import cv2
import numpy as np

AA = cv2.LINE_AA
_cache = {}


# ----------------------------------------------------------------- resplandor
def resplandor(frame, capa, fuerza=1.2, escala=4, sigma=2.5):
    """Suma a 'frame' el halo desenfocado de 'capa' y luego la capa nitida encima."""
    alto, ancho = frame.shape[:2]
    chica = cv2.resize(capa, (max(1, ancho // escala), max(1, alto // escala)), interpolation=cv2.INTER_AREA)
    halo = cv2.GaussianBlur(chica, (0, 0), sigma)
    halo = cv2.resize(halo, (ancho, alto), interpolation=cv2.INTER_LINEAR)
    cv2.addWeighted(frame, 1.0, halo, fuerza, 0, frame)
    cv2.add(frame, capa, frame)


def estela_conica(capa, puntos, color, grosor_max=4):
    """Estela que se afina y se apaga hacia el pasado (se dibuja en la capa de resplandor)."""
    n = len(puntos)
    for k in range(1, n):
        t = k / n
        c = tuple(int(v * (0.15 + 0.85 * t)) for v in color)
        cv2.line(capa, tuple(puntos[k - 1]), tuple(puntos[k]), c, max(1, int(grosor_max * t)), AA)


# ----------------------------------------------------------------- pulsos
class Pulsos:
    """Anillos que se expanden y se desvanecen (por ejemplo, cuando aparece una persona nueva)."""

    def __init__(self, duracion=1.3):
        self.duracion = duracion
        self.lista = []

    def agregar(self, x, y, color):
        self.lista.append((time.time(), int(x), int(y), color))

    def dibujar(self, capa):
        ahora = time.time()
        self.lista = [p for p in self.lista if ahora - p[0] < self.duracion]
        for t0, x, y, color in self.lista:
            edad = (ahora - t0) / self.duracion
            for retraso, grosor in ((0.0, 3), (0.18, 2)):
                e = edad - retraso
                if e <= 0:
                    continue
                brillo = max(0.0, 1 - e)
                cv2.circle(capa, (x, y), int(18 + 130 * e), tuple(int(v * brillo) for v in color), grosor, AA)


# ----------------------------------------------------------------- vineta y foco
def vineta(frame, fuerza=0.42):
    clave = ("vineta", frame.shape[:2])
    if clave not in _cache:
        alto, ancho = frame.shape[:2]
        y, x = np.ogrid[:alto, :ancho]
        d = np.sqrt(((x - ancho / 2) / (ancho / 2)) ** 2 + ((y - alto / 2) / (alto / 2)) ** 2) / 1.4142
        m = np.clip(1 - fuerza * d ** 2.4, 0, 1)
        _cache[clave] = cv2.merge([(m * 255).astype(np.uint8)] * 3)
    cv2.multiply(frame, _cache[clave], frame, scale=1 / 255)


def foco(frame, cajas, oscuridad=0.38):
    """Oscurece el fondo y deja iluminadas a las personas (mascara suavizada)."""
    alto, ancho = frame.shape[:2]
    chica = np.zeros((alto // 4, ancho // 4), np.uint8)
    for x1, y1, x2, y2 in cajas:
        cv2.rectangle(chica, (int(x1) // 4, int(y1) // 4), (int(x2) // 4, int(y2) // 4), 255, -1)
    chica = cv2.GaussianBlur(chica, (0, 0), 7)
    m = cv2.resize(chica, (ancho, alto), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    m = (oscuridad + (1 - oscuridad) * m) * 255
    cv2.multiply(frame, cv2.merge([m.astype(np.uint8)] * 3), frame, scale=1 / 255)


# ----------------------------------------------------------------- mapa de calor
class MapaCalor:
    def __init__(self, escala=8):
        self.escala = escala
        self.acum = None

    def reiniciar(self):
        self.acum = None

    def sumar(self, forma, puntos, dt):
        alto, ancho = forma[:2]
        if self.acum is None or self.acum.shape != (alto // self.escala, ancho // self.escala):
            self.acum = np.zeros((alto // self.escala, ancho // self.escala), np.float32)
        for x, y in puntos:
            cv2.circle(self.acum, (int(x) // self.escala, int(y) // self.escala), 3, float(dt), -1)

    def dibujar(self, frame, alfa=0.6):
        if self.acum is None or self.acum.max() <= 0:
            return
        alto, ancho = frame.shape[:2]
        suave = cv2.GaussianBlur(self.acum, (0, 0), 3.0)
        m = np.clip(suave / max(float(suave.max()), 1e-6), 0, 1)
        color = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        color = cv2.resize(color, (ancho, alto), interpolation=cv2.INTER_LINEAR)
        a = cv2.resize(np.clip(m * 1.8, 0, 1) * alfa, (ancho, alto), interpolation=cv2.INTER_LINEAR)
        a3 = cv2.merge([a, a, a])
        frame[:] = (frame * (1 - a3) + color * a3).astype(np.uint8)


# ----------------------------------------------------------------- paneles
def degradado(frame, x1, y1, x2, y2, arriba=(40, 30, 24), abajo=(16, 13, 12), alfa=0.9):
    """Panel con degradado vertical translucido."""
    alto, ancho = y2 - y1, x2 - x1
    clave = ("grad", alto, ancho, arriba, abajo)
    if clave not in _cache:
        t = np.linspace(0, 1, alto, dtype=np.float32)[:, None, None]
        g = np.array(arriba, np.float32) * (1 - t) + np.array(abajo, np.float32) * t
        _cache[clave] = np.repeat(g, ancho, axis=1).astype(np.uint8)
    roi = frame[y1:y2, x1:x2]
    cv2.addWeighted(_cache[clave], alfa, roi, 1 - alfa, 0, roi)


def curva(frame, x, y, w, h, valores, maximo, color, fondo=(52, 46, 42)):
    """Grafica de area (ocupacion en el tiempo) con relleno translucido y punto final."""
    cv2.rectangle(frame, (x, y), (x + w, y + h), fondo, 1)
    for k in (1, 2, 3):
        cv2.line(frame, (x, y + k * h // 4), (x + w, y + k * h // 4), (40, 36, 33), 1)
    if len(valores) < 2:
        return
    maximo = max(maximo, 1)
    pts = [(x + int(i * w / (len(valores) - 1)), y + h - int(h * 0.9 * v / maximo) - 2)
           for i, v in enumerate(valores)]
    capa = frame.copy()
    cv2.fillPoly(capa, [np.array(pts + [(x + w, y + h), (x, y + h)], np.int32)], color)
    roi = (slice(y, y + h + 1), slice(x, x + w + 1))
    cv2.addWeighted(capa[roi], 0.28, frame[roi], 0.72, 0, frame[roi])
    cv2.polylines(frame, [np.array(pts, np.int32)], False, color, 2, AA)
    cv2.circle(frame, pts[-1], 4, (255, 255, 255), -1, AA)
    cv2.circle(frame, pts[-1], 7, color, 1, AA)


def minimapa(frame, x, y, w, h, gente, rastros, titulo="VISTA CENITAL (aprox.)"):
    """
    Vista desde arriba aproximada: la posicion horizontal es la de la imagen y la vertical se toma
    de los pies de la persona (mas abajo en la imagen = mas cerca de la camara). 'gente' es una lista
    de (id, color, (nx, ny)) con coordenadas normalizadas 0..1.
    """
    roi = frame[y:y + h, x:x + w]
    cv2.addWeighted(np.full_like(roi, (22, 18, 16)), 0.82, roi, 0.18, 0, roi)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (235, 200, 60), 1, AA)
    for k in range(1, 6):                                       # cuadricula del piso
        cv2.line(frame, (x + k * w // 6, y + 22), (x + k * w // 6, y + h), (44, 40, 36), 1)
    for k in range(1, 4):
        cv2.line(frame, (x, y + 22 + k * (h - 22) // 4), (x + w, y + 22 + k * (h - 22) // 4), (44, 40, 36), 1)
    cam = (x + w // 2, y + h - 6)                               # camara y su cono de vision
    cono = np.array([cam, (x + 6, y + 26), (x + w - 6, y + 26)], np.int32)
    capa = frame.copy()
    cv2.fillPoly(capa, [cono], (235, 200, 60))
    cv2.addWeighted(capa[y:y + h, x:x + w], 0.10, frame[y:y + h, x:x + w], 0.90, 0, frame[y:y + h, x:x + w])
    cv2.circle(frame, cam, 5, (235, 200, 60), -1, AA)
    cv2.putText(frame, titulo, (x + 8, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (235, 200, 60), 1, AA)
    for id_p, color, (nx, ny) in gente:
        px = x + 8 + int(nx * (w - 16))
        py = y + 28 + int(ny * (h - 40))
        r = rastros.setdefault(id_p, deque(maxlen=25))
        r.append((px, py))
        for k in range(1, len(r)):
            c = tuple(int(v * k / len(r)) for v in color)
            cv2.line(frame, r[k - 1], r[k], c, 1, AA)
        pulso = 8 + int(3 * np.sin(time.time() * 5 + id_p))
        cv2.circle(frame, (px, py), pulso, color, 1, AA)
        cv2.circle(frame, (px, py), 5, color, -1, AA)
        cv2.putText(frame, str(id_p), (px + 8, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, AA)