"""
Reconocimiento de rostros para dar a cada persona UN solo ID.

Usa dos modelos pequenos de OpenCV (se descargan solos la primera vez, ~40 MB, a la carpeta 'modelos'):
  - YuNet : encuentra rostros.
  - SFace : convierte cada rostro en 128 numeros (su 'huella facial'). Dos fotos de la misma persona
            dan huellas con similitud coseno alta (>= 0.363 segun los autores del modelo).
NO se guardan fotos de rostros: solo la huella de 128 numeros.
Si los modelos no se pueden descargar, el sistema sigue funcionando solo con el color de la ropa.
"""
import os
import urllib.request

import cv2
import numpy as np

BASE = "https://github.com/opencv/opencv_zoo/raw/main/models/"
MODELOS = {
    "face_detection_yunet_2023mar.onnx": BASE + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": BASE + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}


def _descargar(carpeta):
    os.makedirs(carpeta, exist_ok=True)
    for nombre, url in MODELOS.items():
        ruta = os.path.join(carpeta, nombre)
        if os.path.exists(ruta) and os.path.getsize(ruta) > 100_000:
            continue
        print(f"[rostros] descargando {nombre} ...")
        tmp = ruta + ".tmp"
        urllib.request.urlretrieve(url, tmp)
        if os.path.getsize(tmp) < 100_000:               # una pagina de error, no un modelo
            os.remove(tmp)
            raise OSError(f"descarga invalida de {nombre}")
        os.replace(tmp, ruta)


class Rostros:
    def __init__(self, carpeta="modelos", conf_min=0.80, ancho_min_px=28):
        self.ok = False
        self.conf_min = conf_min
        self.ancho_min = ancho_min_px            # rostros mas pequenos que esto no dan una huella fiable
        try:
            _descargar(carpeta)
            self.det = cv2.FaceDetectorYN.create(os.path.join(carpeta, "face_detection_yunet_2023mar.onnx"),
                                                 "", (320, 320), conf_min, 0.3, 5000)
            self.rec = cv2.FaceRecognizerSF.create(os.path.join(carpeta, "face_recognition_sface_2021dec.onnx"), "")
            self.ok = True
        except Exception as e:                   # sin internet, version vieja de OpenCV, etc.
            print(f"[rostros] DESACTIVADO ({e}). Se usara solo el color de la ropa. "
                  f"Instale opencv-python>=4.8 y revise la conexion.")

    def huella(self, frame, caja):
        """Huella facial (vector de 128, norma 1) de la persona dentro de 'caja', o None si no se ve el rostro."""
        if not self.ok:
            return None
        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in caja)
        ancho, alto = x2 - x1, y2 - y1
        if ancho < 20 or alto < 60:
            return None
        # el rostro esta en la parte alta de la caja de la persona
        rx1, rx2 = max(0, x1 - int(0.1 * ancho)), min(w_img, x2 + int(0.1 * ancho))
        ry1, ry2 = max(0, y1 - int(0.05 * alto)), min(h_img, y1 + int(0.45 * alto))
        zona = frame[ry1:ry2, rx1:rx2]
        if zona.shape[0] < 24 or zona.shape[1] < 24:
            return None
        esc = 2.0 if zona.shape[1] < 200 else 1.0   # rostros chicos: se agrandan para que el detector los vea
        if esc != 1.0:
            zona = cv2.resize(zona, None, fx=esc, fy=esc, interpolation=cv2.INTER_CUBIC)
        try:
            self.det.setInputSize((zona.shape[1], zona.shape[0]))
            _, caras = self.det.detect(zona)
            if caras is None or len(caras) == 0:
                return None
            # solo caras que esten en el centro de la caja de ESTA persona (no la de alguien que se le superpone)
            cx_min, cx_max = (x1 - rx1) * esc + 0.15 * ancho * esc, (x2 - rx1) * esc - 0.15 * ancho * esc
            caras = [c for c in caras if cx_min <= c[0] + c[2] / 2 <= cx_max]
            if not caras:
                return None
            cara = max(caras, key=lambda c: c[2] * c[3])       # la mas grande
            if cara[2] / esc < self.ancho_min or cara[14] < self.conf_min:
                return None
            alineada = self.rec.alignCrop(zona, cara)
            v = self.rec.feature(alineada).flatten().astype(np.float64)
        except cv2.error:
            return None
        n = np.linalg.norm(v)
        return v / n if n > 0 else None


def coseno(a, b):
    return float(np.dot(a, b))                   # los dos vectores ya tienen norma 1