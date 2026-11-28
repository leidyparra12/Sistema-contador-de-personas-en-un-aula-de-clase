"""
Logica de conteo por linea virtual (sin dependencias externas).

Recibe, fotograma a fotograma, el ID y la posicion de cada persona seguida y
decide cuando hubo una ENTRADA o una SALIDA.

Protecciones contra errores del seguimiento:
  - Zona muerta (margen): una persona solo cambia de lado cuando se aleja de la
    linea al menos "margen" pixeles. Evita contar por temblor o por quedarse parada
    sobre la linea.
  - Cada ID cuenta una vez por cruce y debe llevar al menos "min_fotogramas" vistos.
  - Enfriamiento: un mismo ID no puede generar dos eventos seguidos en menos de
    "enfriamiento" segundos.
  - Solo cuenta si el cruce ocurre sobre el segmento de la linea (no rodeandola).
  - Si un ID cambia de numero ANTES de llegar a la linea, el conteo no se afecta.
    Si cambia justo sobre la linea, puede perderse un conteo (se mide en las pruebas).

Convencion de sentido:
  El lado "positivo" de la linea es el que queda a la izquierda al ir de p1 a p2
  (en coordenadas de imagen). Con invertir=False, pasar del lado negativo al positivo
  es una ENTRADA. Con invertir=True se intercambian.
"""
import math


class ContadorLinea:
    def __init__(self, p1, p2, invertir=False, margen=15, min_fotogramas=4,
                 enfriamiento=1.5, tolerancia_extremos=0.15):
        self.margen = margen
        self.min_fotogramas = min_fotogramas
        self.enfriamiento = enfriamiento
        self.tolerancia = tolerancia_extremos
        self.entradas = 0
        self.salidas = 0
        self.estado = {}
        self.definir_linea(p1, p2, invertir)

    # ---------- configuracion ----------
    def definir_linea(self, p1, p2, invertir=False):
        self.p1 = (float(p1[0]), float(p1[1]))
        self.p2 = (float(p2[0]), float(p2[1]))
        self.invertir = bool(invertir)
        self.dx = self.p2[0] - self.p1[0]
        self.dy = self.p2[1] - self.p1[1]
        self.largo = math.hypot(self.dx, self.dy)
        if self.largo < 1:
            raise ValueError("Los dos puntos de la linea son practicamente iguales")
        self.estado.clear()  # al mover la linea, los lados anteriores ya no valen

    def reiniciar_contadores(self):
        self.entradas = 0
        self.salidas = 0

    def direccion_entrada(self):
        """Vector unitario (en pixeles de imagen) que apunta hacia donde esta 'adentro'."""
        nx, ny = -self.dy / self.largo, self.dx / self.largo  # normal hacia el lado positivo
        return (-nx, -ny) if self.invertir else (nx, ny)

    # ---------- geometria ----------
    def _distancia_y_posicion(self, centro):
        """(distancia con signo a la linea, posicion t a lo largo del segmento: 0=p1, 1=p2)."""
        cx, cy = centro
        rx, ry = cx - self.p1[0], cy - self.p1[1]
        distancia = (self.dx * ry - self.dy * rx) / self.largo
        t = (rx * self.dx + ry * self.dy) / (self.largo ** 2)
        return distancia, t

    # ---------- actualizacion ----------
    def actualizar(self, id_persona, centro, ahora):
        """
        Procesa la posicion de una persona en este fotograma.
        Devuelve 'entrada', 'salida' o None. 'ahora' es un tiempo en segundos.
        """
        distancia, t = self._distancia_y_posicion(centro)
        est = self.estado.get(id_persona)
        if est is None:
            lado_inicial = 1 if distancia > 0 else -1
            est = {"lado": lado_inicial, "n": 0, "ultimo_cruce": -1e9, "visto": ahora}
            self.estado[id_persona] = est
        est["n"] += 1
        est["visto"] = ahora

        if abs(distancia) < self.margen:
            return None  # zona muerta: no cambia el lado confirmado

        lado = 1 if distancia > 0 else -1
        if lado == est["lado"]:
            return None

        est["lado"] = lado  # cambio de lado confirmado
        if est["n"] < self.min_fotogramas:
            return None
        if not (-self.tolerancia <= t <= 1 + self.tolerancia):
            return None  # cruzo fuera de los extremos de la linea
        if ahora - est["ultimo_cruce"] < self.enfriamiento:
            return None

        est["ultimo_cruce"] = ahora
        entra = (lado > 0) != self.invertir
        if entra:
            self.entradas += 1
            return "entrada"
        self.salidas += 1
        return "salida"

    def limpiar(self, ahora, olvidar_tras=10.0):
        """Borra el estado de los IDs que no se ven hace mas de 'olvidar_tras' segundos."""
        viejos = [i for i, e in self.estado.items() if ahora - e["visto"] > olvidar_tras]
        for i in viejos:
            del self.estado[i]