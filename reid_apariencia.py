"""
Re-identificacion por apariencia (solo durante la ejecucion del programa).

Problema: el seguimiento (ByteTrack) reparte un ID NUEVO cada vez que pierde a una
persona (se tapa con un monitor, sale del cuadro, se agacha, se cruza con otra).

Solucion: este modulo recuerda COMO SE VE cada persona (los colores de la parte de
arriba y de abajo de su cuerpo). Cuando aparece un ID nuevo, lo compara con las
personas que ya salieron: si coincide, le devuelve el MISMO numero que tenia.

Reglas para evitar confusiones:
  - Una persona que esta VISIBLE ahora nunca cede su numero a otra (dos personas a la vez
    no pueden ser la misma).
  - Si dos personas del pasado se parecen igual de bien (ropa identica), no se adivina:
    se asigna un numero nuevo.
  - Si el ID nuevo aparece justo donde acaba de desaparecer alguien (el seguimiento solo
    cambio de numero), se acepta con un umbral mas bajo.
  - La firma de una persona solo se actualiza cuando esta aislada (sin otra persona
    encima), para no mezclar la ropa de dos personas.

Privacidad: la "firma" es un histograma de colores (unos cientos de numeros). No se guarda
ninguna imagen, no sirve para saber QUIEN es la persona, vive solo en la memoria y se
olvida al cerrar el programa o pasado 'memoria_s' segundos sin ver a la persona.

Limitaciones (conviene decirlas en el documento): si dos personas visten colores muy
parecidos puede confundirlas, y si solo se ve la cara (primer plano) casi no hay ropa
para comparar. Funciona mejor con el cuerpo completo, a distancia.
"""
import json
import os

import cv2
import numpy as np

BINS = (12, 4, 5)                         # canales H, S, V del histograma
REGIONES = ((0.20, 0.50), (0.55, 0.90))   # torso y piernas (fraccion del alto de la caja)
SAT_NEUTRO = 40                           # por debajo de esta saturacion el tono no es confiable (gris, negro, blanco)


def _suavizar(h):
    """
    Reparte un poco de cada casilla del histograma en las vecinas (tono circular), para que un
    pequeno cambio de luz que mueva un color a la casilla de al lado no lo vuelva 'otro color'.
    """
    k = (0.3, 0.4, 0.3)
    h = k[0] * np.roll(h, 1, axis=0) + k[1] * h + k[2] * np.roll(h, -1, axis=0)   # tono: circular
    for eje in (1, 2):                                                           # saturacion y brillo
        pad = [(1, 1) if a == eje else (0, 0) for a in range(3)]
        p = np.pad(h, pad, mode="edge")

        def corte(inicio):
            return tuple(slice(inicio, inicio + h.shape[a]) if a == eje else slice(None) for a in range(3))

        h = k[0] * p[corte(0)] + k[1] * p[corte(1)] + k[2] * p[corte(2)]
    return h


def iou(a, b):
    """Interseccion sobre union de dos cajas (x1, y1, x2, y2)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class ReIdentificador:
    def __init__(self, umbral=0.80, umbral_cercano=0.55, margen=0.03, memoria_s=300.0,
                 min_fotogramas=5, alto_min_px=60, ventana_cercana_s=1.5,
                 iou_cercano=0.30, cada_s=0.3, max_firmas=8, umbral_unico=0.55, umbral_dos=0.65, confirmar_s=1.5, vmax_anchos_s=0.5,
                 cara_ok=0.38, cara_no=0.22, rostros=None,
                 esperar_cara_s=4.0, ropa_sin_cara=0.93, margen_sin_cara=0.05):
        self.umbral = umbral                    # similitud minima para reconocer a alguien que ya salio
        self.umbral_cercano = umbral_cercano    # idem, si aparece justo donde desaparecio
        self.margen = margen                    # diferencia minima entre el mejor y el segundo candidato
        self.memoria_s = memoria_s              # cuanto tiempo se recuerda a alguien que no se ve
        self.min_fotogramas = min_fotogramas    # fotogramas de un ID nuevo antes de decidir quien es
        self.alto_min_px = alto_min_px          # alto minimo de la caja para sacar la firma
        self.ventana_cercana_s = ventana_cercana_s
        self.iou_cercano = iou_cercano
        self.max_firmas = max_firmas            # cuantas 'fotos de color' distintas se recuerdan por persona
        self.umbral_unico = umbral_unico        # umbral si solo falta UNA persona por reconocer (descarte)
        self.umbral_dos = umbral_dos            # idem si faltan dos
        self.cada_s = cada_s                    # cada cuanto se refresca la firma de alguien conocido
        self.confirmar_s = confirmar_s          # una persona NUEVA debe verse este tiempo antes de gastar un numero
        self.vmax = vmax_anchos_s               # velocidad maxima creible de una persona, en anchos de imagen por segundo
        self.rostros = rostros                  # objeto reid_rostros.Rostros (o None: solo ropa)
        self.cara_ok = cara_ok                  # similitud facial minima para decir 'es la misma persona'
        self.cara_no = cara_no                  # similitud facial maxima para decir 'es OTRA persona'
        self.esperar_cara_s = esperar_cara_s    # con rostros activos: tiempo maximo que se espera ver la cara antes de decidir solo por ropa
        self.ropa_sin_cara = ropa_sin_cara      # sin cara, la ropa solo vale si es MUY parecida (la ropa de varias personas suele ser parecida)
        self.margen_sin_cara = margen_sin_cara  # y si el segundo candidato queda lejos
        self._pres = 0                          # rostros que aun se pueden calcular en este fotograma
        self.ancho_img = 1280
        self.log_ruta = None                    # si se indica, lo que imprime 'depurar' tambien se guarda en este archivo
        self.depurar = False                    # True: imprime por que se decide cada numero
        self.reiniciar()

    def reiniciar(self):
        self.mapa = {}          # ID interno del seguimiento -> numero visible
        self.mapa_t = {}        # ID interno -> cuando se le asigno ese numero
        self.conflictos = 0     # veces que dos cajas pedian el mismo numero y hubo que separarlas
        self.personas = {}      # numero visible -> {firma, visto, caja, ult_firma}
        self.pendientes = {}    # ID interno nuevo que aun no se ha decidido
        self.siguiente = 1
        self.recuperados = 0    # veces que se le devolvio su numero a alguien que reaparecio

    @property
    def total_personas(self):
        return self.siguiente - 1

    # ------------------------------ rostros ------------------------------
    def _huella(self, frame, caja):
        if self.rostros is None or not self.rostros.ok or self._pres <= 0:
            return None
        self._pres -= 1
        return self.rostros.huella(frame, caja)

    @staticmethod
    def _sim_cara(v, p):
        """Mejor similitud facial entre la huella v y las guardadas de la persona p (None si no hay)."""
        return max((float(np.dot(v, g)) for g in p.get("caras", [])), default=None)

    @staticmethod
    def _agregar_cara(p, v):
        caras = p.setdefault("caras", [])
        if caras:
            sims = [float(np.dot(v, g)) for g in caras]
            k = int(np.argmax(sims))
            if sims[k] > 0.85:                         # casi igual a una guardada: se promedia
                m = 0.8 * caras[k] + 0.2 * v
                caras[k] = m / np.linalg.norm(m)
                return
        caras.append(v)
        if len(caras) > 6:
            caras.pop(0)

    def _rostro_contradice(self, frame, caja, aislada, p, vid, iid, ahora):
        """
        Verifica con el rostro a alguien que ya tiene numero. Si su cara NO es la guardada en dos
        revisiones seguidas, el numero estaba mal puesto: se le quita (volvera a decidirse). Devuelve True si se quito.
        """
        if self.rostros is None or ahora - p.get("t_cara", -9) < 1.0:
            return False
        v = self._huella(frame, caja)
        if v is None:
            return False
        p["t_cara"] = ahora
        s = self._sim_cara(v, p)
        if s is None or s < self.cara_ok:
            # una persona decidida por la ropa puede ser en realidad otra YA conocida: si el rostro coincide claramente con otra, se corrige
            otras = [(self._sim_cara(v, q), qv) for qv, q in self.personas.items()
                     if qv != vid and q.get("caras") and ahora - q["visto"] > 0.5]
            otras = [(sc, qv) for sc, qv in otras if sc is not None and sc >= self.cara_ok and (s is None or sc > s + 0.15)]
            if otras:
                sc, qv = max(otras)
                self.mapa[iid] = qv
                self.mapa_t[iid] = ahora
                q = self.personas[qv]
                self._agregar_cara(q, v)
                q["visto"], q["caja"], q["ult_firma"], q["fallos_cara"] = ahora, tuple(float(x) for x in caja), ahora, 0
                self.recuperados += 1
                if self.depurar:
                    self._log(f"[reid] CORREGIDO: el ID interno {iid} tenia el numero {vid} pero su cara es la de la "
                              f"persona {qv} (similitud {sc:.2f}); ahora es {qv}")
                return True
        if s is None or s >= self.cara_ok:
            self._agregar_cara(p, v)
            p["fallos_cara"] = 0
            return False
        if s < self.cara_no:
            p["fallos_cara"] = p.get("fallos_cara", 0) + 1
            if p["fallos_cara"] >= 2:
                p["fallos_cara"] = 0
                self.mapa.pop(iid, None)
                self.mapa_t.pop(iid, None)
                self.pendientes.pop(iid, None)
                self.conflictos += 1
                if self.depurar:
                    self._log(f"[reid] ROSTRO DISTINTO: el ID interno {iid} tenia el numero {vid} pero su cara "
                              f"no coincide (similitud {s:.2f} < {self.cara_no}); se vuelve a decidir")
                return True
        return False

    # ------------------------------ firma ------------------------------
    def calcular_firma(self, frame, caja):
        """Histograma de color del torso y de las piernas. None si la caja es muy pequena."""
        alto_img, ancho_img = frame.shape[:2]
        x1, y1 = max(0, int(caja[0])), max(0, int(caja[1]))
        x2, y2 = min(ancho_img, int(caja[2])), min(alto_img, int(caja[3]))
        ancho, alto = x2 - x1, y2 - y1
        if alto < self.alto_min_px or ancho < 20:
            return None
        cx1, cx2 = x1 + int(0.2 * ancho), x2 - int(0.2 * ancho)   # franja central: evita el fondo
        recorte = frame[y1:y2, cx1:cx2]
        if recorte.size == 0:
            return None
        hsv = cv2.cvtColor(recorte, cv2.COLOR_BGR2HSV)
        hsv[..., 0][hsv[..., 1] < SAT_NEUTRO] = 0      # colores neutros: el tono es solo ruido
        # brillo relativo: se compensa el nivel medio de luz de la escena (otra hora, otra zona del salon)
        v = hsv[..., 2].astype(np.int16)
        hsv[..., 2] = np.clip(v - int(np.median(v)) + 128, 0, 255).astype(np.uint8)
        partes = []
        for a, b in REGIONES:
            zona = hsv[int(a * alto):int(b * alto)]
            if zona.size == 0:
                return None
            h = cv2.calcHist([zona], [0, 1, 2], None, list(BINS), [0, 180, 0, 256, 0, 256])
            h = _suavizar(h.reshape(BINS)).flatten()
            total = h.sum()
            if total <= 0:
                return None
            partes.append(h / total)
        return np.concatenate(partes).astype(np.float64)

    @staticmethod
    def similitud(f1, f2):
        """Coeficiente de Bhattacharyya promedio de las regiones: 1 = identicas, 0 = nada en comun."""
        n = len(REGIONES)
        k = f1.size // n
        return float(sum(np.sqrt(f1[r * k:(r + 1) * k] * f2[r * k:(r + 1) * k]).sum() for r in range(n)) / n)

    def _sim_persona(self, firma, p):
        """Similitud con la persona: la mejor de sus firmas guardadas (distinta distancia, postura, luz)."""
        return max((self.similitud(firma, g) for g in p["firmas"]), default=0.0)

    def _agregar(self, p, f):
        """Guarda la firma nueva: si es parecida a una existente la mezcla, si es distinta la agrega."""
        if not p["firmas"]:
            p["firmas"].append(f)
            return
        sims = [self.similitud(f, g) for g in p["firmas"]]
        k = int(np.argmax(sims))
        if sims[k] < 0.90 and len(p["firmas"]) < self.max_firmas:
            p["firmas"].append(f)
        else:
            p["firmas"][k] = 0.85 * p["firmas"][k] + 0.15 * f

    @staticmethod
    def _aislada(i, cajas):
        """True si la caja i no esta encimada con otra (mas del 10% de la menor)."""
        a = cajas[i]
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        for j, b in enumerate(cajas):
            if j == i:
                continue
            ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
            if ix * iy > 0.10 * max(1.0, min(area_a, area_b)):
                return False
        return True

    # ----------------------------- principal -----------------------------
    def asignar(self, frame, cajas, ids_internos, ahora):
        """
        Recibe las cajas y los IDs internos del seguimiento de este fotograma y devuelve,
        para cada una, el numero visible (1, 2, 3...) o None si todavia se esta decidiendo.
        'ahora' es el tiempo en segundos.
        """
        self.ancho_img = frame.shape[1]
        self._pres = 3                                # tope de rostros por fotograma (cuida la velocidad)
        self._limpiar(ahora, set(ids_internos))
        activos = {self.mapa[i] for i in ids_internos if i in self.mapa}
        salida = []
        for idx, (caja, iid) in enumerate(zip(cajas, ids_internos)):
            aislada = self._aislada(idx, cajas)
            if caja[0] <= 3 or caja[2] >= frame.shape[1] - 3:
                aislada = False                       # entrando por un lado: cuerpo cortado, la ropa no es fiable

            if iid in self.mapa:                      # ya sabemos quien es
                vid = self.mapa[iid]
                p = self.personas[vid]
                if self._rostro_contradice(frame, caja, aislada, p, vid, iid, ahora):
                    activos.discard(vid)              # el numero estaba mal puesto: sigue como ID nuevo
                else:
                    p["visto"], p["caja"] = ahora, tuple(caja)
                    if aislada and ahora - p["ult_firma"] >= self.cada_s:
                        f = self.calcular_firma(frame, caja)
                        if f is not None:
                            self._agregar(p, f)
                            p["ult_firma"] = ahora
                    salida.append(vid)
                    continue

            # ID nuevo: se junta su firma durante unos fotogramas y luego se decide
            pend = self.pendientes.setdefault(
                iid, {"suma": None, "n": 0, "suma_a": None, "n_a": 0, "vistos": 0, "caja": tuple(caja), "t0": ahora})
            pend["vistos"] += 1
            pend["caja"] = tuple(caja)
            if ahora - pend.get("t_cara", -9) >= 0.2 and len(pend.setdefault("caras", [])) < 5:
                pend["t_cara"] = ahora
                v = self._huella(frame, caja)
                if v is not None:
                    pend["caras"].append(v)
            f = self.calcular_firma(frame, caja)
            if f is not None:
                pend["suma"] = f.copy() if pend["suma"] is None else pend["suma"] + f
                pend["n"] += 1
                if aislada:
                    pend["suma_a"] = f.copy() if pend["suma_a"] is None else pend["suma_a"] + f
                    pend["n_a"] += 1
            tope = 4 * self.min_fotogramas
            listo = pend["n_a"] >= self.min_fotogramas or (pend["vistos"] >= tope and pend["n"] >= 1)
            sin_firma = pend["vistos"] >= tope and pend["n"] == 0
            if listo or sin_firma:
                vid = self._decidir(iid, pend, activos, ahora)
                if vid is None:                       # aun no se confirma que sea una persona nueva
                    salida.append(None)
                else:
                    activos.add(vid)
                    salida.append(vid)
            else:
                salida.append(None)
        self._separar_repetidos(ids_internos, salida)
        return salida

    def _separar_repetidos(self, ids_internos, salida):
        """
        Garantia: en un mismo fotograma NUNCA hay dos personas con el mismo numero.
        Si el seguimiento revive un ID viejo mientras otro ID ya tomo ese numero, se queda con el numero
        el que lo tenia desde antes; el otro pierde el numero y se vuelve a decidir (sera una persona nueva).
        """
        por_numero = {}
        for k, vid in enumerate(salida):
            if vid is not None:
                por_numero.setdefault(vid, []).append(k)
        for vid, ks in por_numero.items():
            if len(ks) < 2:
                continue
            ks.sort(key=lambda k: self.mapa_t.get(ids_internos[k], float("inf")))
            for k in ks[1:]:
                self.mapa.pop(ids_internos[k], None)
                self.mapa_t.pop(ids_internos[k], None)
                salida[k] = None
                self.conflictos += 1
                if self.depurar:
                    self._log(f"[reid] CONFLICTO: dos personas pedian el numero {vid}; el ID interno "
                              f"{ids_internos[k]} se separa y se vuelve a decidir")

    def _log(self, texto):
        print(texto)
        if self.log_ruta:
            try:
                with open(self.log_ruta, "a", encoding="utf-8") as f:
                    f.write(texto + "\n")
            except OSError:
                pass

    def reforzar(self, frame, cajas, ids_internos, ahora):
        """
        Refuerzo con una captura: para cada persona ya identificada y no encimada con otra,
        agrega a su memoria la apariencia de ESTE momento (ropa, luz y postura de ahora).
        Devuelve cuantas personas se reforzaron.
        """
        n = 0
        for idx, (caja, iid) in enumerate(zip(cajas, ids_internos)):
            vid = self.mapa.get(iid)
            if vid is None or vid not in self.personas or not self._aislada(idx, cajas):
                continue
            f = self.calcular_firma(frame, caja)
            if f is None:
                continue
            p = self.personas[vid]
            self._agregar(p, f)
            self._pres = 1
            v = self._huella(frame, caja)
            if v is not None:
                self._agregar_cara(p, v)
            p["visto"], p["caja"], p["ult_firma"] = ahora, tuple(float(v) for v in caja), ahora
            n += 1
        return n

    def _salto_imposible(self, caja, c, ahora):
        """True si, para ser la persona 'c', tendria que haberse movido mas rapido de lo posible."""
        dt = ahora - c["visto"]
        if dt > 2.0:
            return False                               # paso mucho tiempo: pudo ir a cualquier lado
        ax, ay = (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2
        bx, by = (c["caja"][0] + c["caja"][2]) / 2, (c["caja"][1] + c["caja"][3]) / 2
        ancho_caja = max(caja[2] - caja[0], c["caja"][2] - c["caja"][0])
        distancia = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
        return distancia > ancho_caja + self.vmax * self.ancho_img * max(dt, 0.1)

    def _decidir(self, iid, pend, activos, ahora):
        if pend["n_a"] >= self.min_fotogramas:
            firma = pend["suma_a"] / pend["n_a"]
        elif pend["n"] > 0:
            firma = pend["suma"] / pend["n"]
        else:
            firma = None

        cara = None
        if pend.get("caras"):
            m = np.mean(pend["caras"], axis=0)
            cara = m / np.linalg.norm(m)
        hay_caras_guardadas = self.rostros is not None and self.rostros.ok and any(c.get("caras") for c in self.personas.values())
        if cara is None and hay_caras_guardadas and ahora - pend["t0"] < self.esperar_cara_s:
            return None                                # se espera a ver su cara: la ropa sola confunde a personas parecidas
        vid = None
        lineas = []
        por_cara = {}                                  # persona -> similitud facial (solo si ambos tienen rostro)
        if cara is not None:
            for cvid, c in self.personas.items():
                sc = self._sim_cara(cara, c)
                if sc is not None:
                    por_cara[cvid] = sc
        if self.depurar:
            lineas.append(f"[reid] ID interno {iid} nuevo (caja {tuple(int(v) for v in pend['caja'])}, "
                          f"{pend['n_a']} fotogramas aislados de {pend['vistos']}, visto {ahora - pend['t0']:.1f} s). Comparado con:")
            for cvid, c in self.personas.items():
                if firma is not None and c["firmas"]:
                    act = "VISIBLE ahora" if cvid in activos else f"visto hace {ahora - c['visto']:.0f} s"
                    cs = f", ROSTRO {por_cara[cvid]:.2f}" if cvid in por_cara else ""
                    lineas.append(f"        persona {cvid}: ropa {self._sim_persona(firma, c):.2f}{cs} ({act})")
        if cara is not None:                           # 1) el rostro manda: si coincide, es esa persona
            ok = [(sc, cv) for cv, sc in por_cara.items() if cv not in activos and sc >= self.cara_ok]
            if ok:
                vid = max(ok)[1]
                self.recuperados += 1
                if self.depurar:
                    lineas.append(f"[reid]   rostro coincide con la persona {vid} ({max(ok)[0]:.2f})")
        if vid is None and firma is not None:
            candidatos = []
            ausentes = [v for v, c in self.personas.items()
                        if v not in activos and c["firmas"] and ahora - c["visto"] <= self.memoria_s]
            # descarte: si solo falta una (o dos) personas por reaparecer, es mas probable que sea una de ellas
            umbral_base = (min(self.umbral, self.umbral_unico) if len(ausentes) == 1 else
                           min(self.umbral, self.umbral_dos) if len(ausentes) == 2 else self.umbral)
            sin_cara_estricto = cara is None and hay_caras_guardadas
            if sin_cara_estricto:                      # sin rostro no se adivina con umbrales flojos
                umbral_base = max(umbral_base, self.ropa_sin_cara)
            for cvid, c in self.personas.items():
                if por_cara.get(cvid, 1.0) < self.cara_no:
                    continue                           # su cara es de OTRA persona: no se le puede dar ese numero
                if cvid in activos or not c["firmas"]:
                    continue                           # esta visible ahora, o no hay con que comparar
                if ahora - c["visto"] > self.memoria_s:
                    continue
                if self._salto_imposible(pend["caja"], c, pend["t0"]):   # se mide hasta que APARECIO, no hasta ahora
                    continue                           # aparecio demasiado lejos de donde se vio hace un instante
                sim = self._sim_persona(firma, c)
                cercano = (ahora - c["visto"] <= self.ventana_cercana_s
                           and iou(pend["caja"], c["caja"]) >= self.iou_cercano)
                if sim >= (self.umbral_cercano if cercano else umbral_base):
                    candidatos.append((sim, cercano, cvid))
            if candidatos:
                candidatos.sort(reverse=True)
                mejor = candidatos[0]
                margen = max(self.margen, self.margen_sin_cara) if sin_cara_estricto else self.margen
                ambiguo = len(candidatos) > 1 and not mejor[1] and mejor[0] - candidatos[1][0] < margen
                if not ambiguo:
                    vid = mejor[2]
                    self.recuperados += 1

        if vid is None and ahora - pend["t0"] < self.confirmar_s:
            return None                                # puede ser un ID pasajero del seguimiento: esperar antes de dar un numero
        if self.depurar:
            lineas.append(f"[reid]   -> {'persona nueva' if vid is None else 'reconocida como'} "
                          f"{self.siguiente if vid is None else vid}   (umbral {self.umbral})")
            for l in lineas:
                self._log(l)
        if vid is None:                                # persona nueva
            vid = self.siguiente
            self.siguiente += 1
            self.personas[vid] = {"firmas": [] if firma is None else [firma], "visto": ahora,
                                  "caja": pend["caja"], "ult_firma": ahora, "caras": []}
            if cara is not None:
                self.personas[vid]["caras"].append(cara)
        else:                                          # reconocida: se actualiza lo que se recuerda
            p = self.personas[vid]
            if firma is not None:
                self._agregar(p, firma)
            if cara is not None:
                self._agregar_cara(p, cara)
            p["visto"], p["caja"], p["ult_firma"] = ahora, pend["caja"], ahora
        self.mapa[iid] = vid
        self.mapa_t[iid] = ahora
        self.pendientes.pop(iid, None)
        return vid

    def _limpiar(self, ahora, presentes):
        for iid in [i for i in self.pendientes if i not in presentes]:
            del self.pendientes[iid]                   # el ID desaparecio antes de decidirse
        viejos = [v for v, p in self.personas.items() if ahora - p["visto"] > self.memoria_s]
        if viejos:
            for v in viejos:
                del self.personas[v]
            self.mapa = {i: v for i, v in self.mapa.items() if v in self.personas}

    # ------------------------- guardar / cargar -------------------------
    def exportar(self):
        """Todo lo que se recuerda, como diccionario simple (colores de ropa, sin imagenes)."""
        return {"siguiente": self.siguiente, "recuperados": self.recuperados, "personas": {
            str(v): {"firmas": [[round(float(x), 6) for x in g] for g in p["firmas"]],
                     "visto": float(p["visto"]), "caja": [float(x) for x in p["caja"]],
                     "caras": [[round(float(x), 5) for x in g] for g in p.get("caras", [])]}
            for v, p in self.personas.items()}}

    def importar(self, datos, ahora):
        """Recupera lo exportado. Devuelve cuantas personas se cargaron."""
        try:
            personas = {}
            for v, p in datos["personas"].items():
                if ahora - p["visto"] > self.memoria_s:
                    continue                                   # ya caduco
                personas[int(v)] = {"firmas": [np.array(g, dtype=np.float64) for g in p.get("firmas", [])],
                                    "visto": p["visto"], "caja": tuple(p["caja"]), "ult_firma": p["visto"],
                                    "caras": [np.array(g, dtype=np.float64) for g in p.get("caras", [])]}
            self.personas = personas
            self.siguiente = int(datos["siguiente"])
            self.recuperados = 0                       # el contador es solo de esta ejecucion
            return len(personas)
        except (ValueError, KeyError, TypeError):
            return 0

    def guardar(self, ruta):
        """Version en archivo JSON (por si no se usa base de datos)."""
        tmp = ruta + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.exportar(), f)
        os.replace(tmp, ruta)

    def cargar(self, ruta, ahora):
        if not os.path.exists(ruta):
            return 0
        try:
            with open(ruta, encoding="utf-8") as f:
                return self.importar(json.load(f), ahora)
        except (OSError, ValueError):
            return 0

    def olvidar_todo(self, ruta=None):
        self.reiniciar()
        if ruta and os.path.exists(ruta):
            os.remove(ruta)