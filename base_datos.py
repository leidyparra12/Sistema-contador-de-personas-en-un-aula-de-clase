"""
Capa de base de datos del sistema de conteo (SQLite).

Guarda SOLO datos numericos: eventos de entrada/salida, reinicios del aforo y el
registro de funcionamiento del sistema. No guarda imagenes ni datos que
identifiquen a las personas (tampoco los IDs del seguimiento).

Prueba rapida (crea una BD de demostracion y muestra los resultados):
    python base_datos.py

Uso desde otro script:
    from base_datos import BaseDatos
    bd = BaseDatos()                                   # crea/abre conteo.db
    id_aula = bd.obtener_o_crear_aula("Sala de computo 1", capacidad=30)
    bd.registrar_evento(id_aula, "entrada")
    print(bd.aforo_actual(id_aula))
"""
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

RUTA_POR_DEFECTO = "conteo.db"
FORMATO_FECHA = "%Y-%m-%d %H:%M:%S"

ESQUEMA = """
CREATE TABLE IF NOT EXISTS aula (
    id_aula   INTEGER PRIMARY KEY AUTOINCREMENT,
    nombre    TEXT NOT NULL UNIQUE,
    capacidad INTEGER
);

-- Cada cruce de la linea virtual (y cada reinicio del aforo) es un evento.
CREATE TABLE IF NOT EXISTS evento_conteo (
    id_evento  INTEGER PRIMARY KEY AUTOINCREMENT,
    id_aula    INTEGER NOT NULL REFERENCES aula(id_aula),
    fecha_hora TEXT    NOT NULL,                 -- 'AAAA-MM-DD HH:MM:SS'
    tipo       TEXT    NOT NULL CHECK (tipo IN ('entrada', 'salida', 'reinicio')),
    valor      INTEGER,                          -- solo se usa en 'reinicio'
    ruta_foto  TEXT                              -- opcional: ruta del archivo de la foto del evento
);
CREATE INDEX IF NOT EXISTS idx_evento_aula_fecha
    ON evento_conteo (id_aula, fecha_hora);

-- Captura periodica de la camara (por ejemplo cada 30 minutos): archivo de imagen + datos.
CREATE TABLE IF NOT EXISTS captura_periodica (
    id_captura  INTEGER PRIMARY KEY AUTOINCREMENT,
    id_aula     INTEGER NOT NULL REFERENCES aula(id_aula),
    fecha_hora  TEXT    NOT NULL,                -- 'AAAA-MM-DD HH:MM:SS'
    ruta_foto   TEXT    NOT NULL,                -- la imagen vive en un archivo; aqui solo su ruta
    n_personas  INTEGER NOT NULL,                -- personas detectadas en esa captura
    ids         TEXT                             -- IDs visibles separados por coma, ej. '1,3,4'
);
CREATE INDEX IF NOT EXISTS idx_captura_aula_fecha
    ON captura_periodica (id_aula, fecha_hora);

-- Clases (sesiones): el profesor/equipo la inicia y la termina; dentro se mide el tiempo de cada persona.
CREATE TABLE IF NOT EXISTS clase (
    id_clase         INTEGER PRIMARY KEY AUTOINCREMENT,
    id_aula          INTEGER NOT NULL REFERENCES aula(id_aula),
    nombre           TEXT    NOT NULL,
    inicio           TEXT    NOT NULL,
    fin              TEXT,                        -- NULL mientras la clase esta en curso
    max_presentes    INTEGER NOT NULL DEFAULT 0,  -- mayor cantidad de personas a la vez
    ultima_actividad TEXT
);

-- Tiempo que cada persona (ID) estuvo frente a la camara durante una clase.
CREATE TABLE IF NOT EXISTS presencia_clase (
    id_clase    INTEGER NOT NULL REFERENCES clase(id_clase),
    id_persona  INTEGER NOT NULL,
    segundos    REAL    NOT NULL DEFAULT 0,
    primera_vez TEXT,
    ultima_vez  TEXT,
    PRIMARY KEY (id_clase, id_persona)
);

-- Personas identificadas por el sistema (solo el numero y cuando se vio; sin nombre ni imagen).
CREATE TABLE IF NOT EXISTS persona (
    id_aula     INTEGER NOT NULL REFERENCES aula(id_aula),
    id_persona  INTEGER NOT NULL,
    primera_vez TEXT NOT NULL,
    ultima_vez  TEXT NOT NULL,
    PRIMARY KEY (id_aula, id_persona)
);

-- Memoria de reconocimiento (colores de ropa) para que cada persona conserve su ID. Una fila por aula.
CREATE TABLE IF NOT EXISTS estado_reid (
    id_aula     INTEGER PRIMARY KEY REFERENCES aula(id_aula),
    datos       TEXT NOT NULL,
    actualizado TEXT NOT NULL
);

-- Estado en vivo: lo que el programa de la camara publica cada segundo para la pagina web.
CREATE TABLE IF NOT EXISTS estado_vivo (
    id_aula     INTEGER PRIMARY KEY REFERENCES aula(id_aula),
    actualizado TEXT    NOT NULL,
    presentes   INTEGER NOT NULL,
    capacidad   INTEGER,
    id_clase    INTEGER,                          -- clase en curso (NULL si no hay)
    datos       TEXT                              -- JSON: personas visibles, tiempos, FPS
);

-- Ordenes que la pagina web le deja al programa de la camara (iniciar / terminar clase).
CREATE TABLE IF NOT EXISTS comando (
    id_comando INTEGER PRIMARY KEY AUTOINCREMENT,
    id_aula    INTEGER NOT NULL REFERENCES aula(id_aula),
    tipo       TEXT    NOT NULL CHECK (tipo IN ('iniciar_clase', 'terminar_clase')),
    nombre     TEXT,
    creado     TEXT    NOT NULL,
    atendido   INTEGER NOT NULL DEFAULT 0
);

-- Personas presentes cada pocos segundos durante una clase (para la grafica de ocupacion).
CREATE TABLE IF NOT EXISTS muestra_ocupacion (
    id_clase  INTEGER NOT NULL REFERENCES clase(id_clase),
    momento   TEXT    NOT NULL,
    presentes INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_muestra_clase ON muestra_ocupacion (id_clase, momento);

-- Programacion de clases: la llena el formulario de la pagina web (docente, asignatura y horario).
CREATE TABLE IF NOT EXISTS programacion_clase (
    id_programacion INTEGER PRIMARY KEY AUTOINCREMENT,
    id_aula     INTEGER NOT NULL REFERENCES aula(id_aula),
    docente     TEXT    NOT NULL,
    asignatura  TEXT    NOT NULL,
    fecha       TEXT    NOT NULL,                 -- 'AAAA-MM-DD'
    hora_inicio TEXT    NOT NULL,                 -- 'HH:MM'
    hora_fin    TEXT    NOT NULL,                 -- 'HH:MM'
    estado      TEXT    NOT NULL DEFAULT 'pendiente'
                CHECK (estado IN ('pendiente', 'en_curso', 'finalizada')),
    id_clase    INTEGER REFERENCES clase(id_clase),   -- la clase real que se registro con estos datos
    creado      TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_prog_aula_fecha ON programacion_clase (id_aula, fecha, hora_inicio);

-- Bitacora de funcionamiento: inicios, cierres, errores de camara, FPS, etc.
CREATE TABLE IF NOT EXISTS registro_sistema (
    id_registro INTEGER PRIMARY KEY AUTOINCREMENT,
    id_aula     INTEGER REFERENCES aula(id_aula),
    fecha_hora  TEXT NOT NULL,
    nivel       TEXT NOT NULL CHECK (nivel IN ('info', 'aviso', 'error')),
    mensaje     TEXT NOT NULL,
    fps         REAL
);
"""


def _ahora():
    return datetime.now().strftime(FORMATO_FECHA)


class BaseDatos:
    def __init__(self, ruta=RUTA_POR_DEFECTO):
        self.ruta = str(ruta)
        con = self._conectar()
        try:
            # WAL permite que la aplicacion web lea mientras el contador escribe.
            # Si el disco o la carpeta no lo soportan, se sigue con el modo normal.
            try:
                con.execute("PRAGMA journal_mode = WAL")
            except sqlite3.Error:
                pass
            con.executescript(ESQUEMA)
            # Bases creadas con la version anterior: agregar la columna de la foto
            columnas = [f[1] for f in con.execute("PRAGMA table_info(evento_conteo)")]
            if "ruta_foto" not in columnas:
                con.execute("ALTER TABLE evento_conteo ADD COLUMN ruta_foto TEXT")
            # Bases creadas con versiones anteriores: columnas nuevas de la clase y de las capturas
            for tabla, columna, tipo in (("clase", "docente", "TEXT"), ("clase", "asignatura", "TEXT"),
                                         ("clase", "prog_inicio", "TEXT"), ("clase", "prog_fin", "TEXT"),
                                         ("clase", "id_programacion", "INTEGER"),
                                         ("captura_periodica", "id_clase", "INTEGER")):
                existentes = [f[1] for f in con.execute(f"PRAGMA table_info({tabla})")]
                if columna not in existentes:
                    con.execute(f"ALTER TABLE {tabla} ADD COLUMN {columna} {tipo}")
            con.commit()
        finally:
            con.close()

    # ---------- conexion ----------
    def _conectar(self):
        con = sqlite3.connect(self.ruta, timeout=10)
        con.execute("PRAGMA foreign_keys = ON")
        return con

    @contextmanager
    def _sesion(self):
        """Abre una conexion, confirma los cambios al final y la cierra."""
        con = self._conectar()
        try:
            with con:
                yield con
        finally:
            con.close()

    # ---------- aulas ----------
    def obtener_o_crear_aula(self, nombre, capacidad=None):
        with self._sesion() as con:
            fila = con.execute("SELECT id_aula FROM aula WHERE nombre = ?",
                               (nombre,)).fetchone()
            if fila:
                if capacidad is not None:
                    con.execute("UPDATE aula SET capacidad = ? WHERE id_aula = ?",
                                (capacidad, fila[0]))
                return fila[0]
            cur = con.execute("INSERT INTO aula (nombre, capacidad) VALUES (?, ?)",
                              (nombre, capacidad))
            return cur.lastrowid

    # ---------- eventos de conteo ----------
    def registrar_evento(self, id_aula, tipo, fecha_hora=None, ruta_foto=None):
        """
        Guarda una 'entrada' o una 'salida'. Devuelve el id del evento.
        ruta_foto (opcional): ruta del archivo con la foto del evento. La imagen NO se
        guarda en la base de datos, solo su ruta.
        """
        if tipo not in ("entrada", "salida"):
            raise ValueError("tipo debe ser 'entrada' o 'salida' "
                             "(para reiniciar use reiniciar_aforo)")
        with self._sesion() as con:
            cur = con.execute(
                "INSERT INTO evento_conteo (id_aula, fecha_hora, tipo, ruta_foto) "
                "VALUES (?, ?, ?, ?)",
                (id_aula, fecha_hora or _ahora(), tipo, ruta_foto))
            return cur.lastrowid

    def reiniciar_aforo(self, id_aula, valor=0, fecha_hora=None):
        """
        Registra un reinicio (o una correccion manual al valor real).
        No borra el historial: el aforo se calcula desde el ultimo reinicio.
        """
        with self._sesion() as con:
            cur = con.execute(
                "INSERT INTO evento_conteo (id_aula, fecha_hora, tipo, valor) "
                "VALUES (?, ?, 'reinicio', ?)",
                (id_aula, fecha_hora or _ahora(), int(valor)))
            return cur.lastrowid

    # ---------- consultas ----------
    @staticmethod
    def _aforo_bruto(con, id_aula):
        fila = con.execute(
            "SELECT id_evento, valor FROM evento_conteo "
            "WHERE id_aula = ? AND tipo = 'reinicio' "
            "ORDER BY id_evento DESC LIMIT 1", (id_aula,)).fetchone()
        id_base, base = (fila[0], fila[1] or 0) if fila else (0, 0)
        entradas, salidas = con.execute(
            "SELECT COALESCE(SUM(tipo = 'entrada'), 0), COALESCE(SUM(tipo = 'salida'), 0) "
            "FROM evento_conteo WHERE id_aula = ? AND id_evento > ?",
            (id_aula, id_base)).fetchone()
        return base + entradas - salidas

    def aforo_bruto(self, id_aula):
        """Aforo calculado sin limitar a 0 (si es negativo, el conteo fallo en algun cruce)."""
        with self._sesion() as con:
            return self._aforo_bruto(con, id_aula)

    def aforo_actual(self, id_aula):
        """Personas en el salon: valor del ultimo reinicio + entradas - salidas. Nunca negativo."""
        return max(0, self.aforo_bruto(id_aula))

    def resumen_dia(self, id_aula, fecha=None):
        """(entradas, salidas) de un dia. 'fecha' en formato AAAA-MM-DD; por defecto, hoy."""
        fecha = fecha or datetime.now().strftime("%Y-%m-%d")
        with self._sesion() as con:
            return con.execute(
                "SELECT COALESCE(SUM(tipo = 'entrada'), 0), COALESCE(SUM(tipo = 'salida'), 0) "
                "FROM evento_conteo WHERE id_aula = ? AND date(fecha_hora) = ?",
                (id_aula, fecha)).fetchone()

    def reporte_por_franja(self, id_aula, fecha_desde, fecha_hasta):
        """Entradas y salidas por hora. Devuelve [(franja, entradas, salidas), ...]."""
        with self._sesion() as con:
            return con.execute(
                "SELECT strftime('%Y-%m-%d %H:00', fecha_hora) AS franja, "
                "       SUM(tipo = 'entrada'), SUM(tipo = 'salida') "
                "FROM evento_conteo "
                "WHERE id_aula = ? AND tipo IN ('entrada', 'salida') "
                "  AND date(fecha_hora) BETWEEN ? AND ? "
                "GROUP BY franja ORDER BY franja",
                (id_aula, fecha_desde, fecha_hasta)).fetchall()

    def historial(self, id_aula, limite=50):
        """Ultimos eventos, del mas reciente al mas antiguo: [(fecha_hora, tipo, valor, ruta_foto), ...]."""
        with self._sesion() as con:
            return con.execute(
                "SELECT fecha_hora, tipo, valor, ruta_foto FROM evento_conteo "
                "WHERE id_aula = ? ORDER BY id_evento DESC LIMIT ?",
                (id_aula, limite)).fetchall()

    def listar_aulas(self):
        """[(id_aula, nombre, capacidad), ...]"""
        with self._sesion() as con:
            return con.execute("SELECT id_aula, nombre, capacidad FROM aula ORDER BY id_aula").fetchall()

    # ---------- capturas periodicas ----------
    def registrar_captura(self, id_aula, ruta_foto, n_personas, ids=(), fecha_hora=None, id_clase=None):
        with self._sesion() as con:
            con.execute(
                "INSERT INTO captura_periodica (id_aula, fecha_hora, ruta_foto, n_personas, ids, id_clase) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (id_aula, fecha_hora or _ahora(), str(ruta_foto), int(n_personas),
                 ",".join(str(i) for i in ids), id_clase))

    def listar_capturas(self, id_aula, limite=20):
        """[(fecha_hora, ruta_foto, n_personas, ids), ...], de la mas reciente a la mas antigua."""
        with self._sesion() as con:
            return con.execute(
                "SELECT fecha_hora, ruta_foto, n_personas, ids FROM captura_periodica "
                "WHERE id_aula = ? ORDER BY fecha_hora DESC LIMIT ?", (id_aula, limite)).fetchall()

    def borrar_capturas_viejas(self, dias):
        """Borra de la base las capturas con mas de 'dias' dias y devuelve las rutas de sus archivos."""
        limite = (datetime.now() - timedelta(days=dias)).strftime(FORMATO_FECHA)
        with self._sesion() as con:
            rutas = [f[0] for f in con.execute(
                "SELECT ruta_foto FROM captura_periodica WHERE fecha_hora < ?", (limite,))]
            con.execute("DELETE FROM captura_periodica WHERE fecha_hora < ?", (limite,))
        return rutas

    # ---------- clases ----------
    def cerrar_clases_abiertas(self, id_aula):
        """Si el programa se cerro mal, deja cerradas las clases que quedaron abiertas. Devuelve cuantas."""
        with self._sesion() as con:
            cur = con.execute(
                "UPDATE clase SET fin = COALESCE(ultima_actividad, inicio) "
                "WHERE id_aula = ? AND fin IS NULL", (id_aula,))
            return cur.rowcount

    def iniciar_clase(self, id_aula, nombre, fecha_hora=None, docente=None, asignatura=None,
                      prog_inicio=None, prog_fin=None, id_programacion=None):
        ahora = fecha_hora or _ahora()
        with self._sesion() as con:
            cur = con.execute(
                "INSERT INTO clase (id_aula, nombre, inicio, ultima_actividad, docente, asignatura, "
                "prog_inicio, prog_fin, id_programacion) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (id_aula, nombre, ahora, ahora, docente, asignatura, prog_inicio, prog_fin, id_programacion))
            return cur.lastrowid

    def cerrar_clase(self, id_clase, fecha_hora=None):
        with self._sesion() as con:
            con.execute("UPDATE clase SET fin = ?, ultima_actividad = ? WHERE id_clase = ?",
                        (fecha_hora or _ahora(),) * 2 + (id_clase,))

    def actualizar_clase(self, id_clase, max_presentes, presencia):
        """
        presencia: {id_persona: (segundos, primera_vez, ultima_vez)}. Guarda el avance de la clase.
        """
        ahora = _ahora()
        with self._sesion() as con:
            con.execute("UPDATE clase SET max_presentes = ?, ultima_actividad = ? WHERE id_clase = ?",
                        (int(max_presentes), ahora, id_clase))
            con.executemany(
                "INSERT INTO presencia_clase (id_clase, id_persona, segundos, primera_vez, ultima_vez) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(id_clase, id_persona) DO UPDATE SET "
                "segundos = excluded.segundos, ultima_vez = excluded.ultima_vez",
                [(id_clase, int(i), float(s), p, u) for i, (s, p, u) in presencia.items()])

    def listar_clases(self, id_aula, limite=20):
        """[(id_clase, nombre, inicio, fin, max_presentes, n_personas), ...], la mas reciente primero."""
        with self._sesion() as con:
            return con.execute(
                "SELECT c.id_clase, c.nombre, c.inicio, c.fin, c.max_presentes, "
                "       (SELECT COUNT(*) FROM presencia_clase p WHERE p.id_clase = c.id_clase) "
                "FROM clase c WHERE c.id_aula = ? ORDER BY c.id_clase DESC LIMIT ?",
                (id_aula, limite)).fetchall()

    def datos_clase(self, id_clase):
        with self._sesion() as con:
            return con.execute(
                "SELECT nombre, inicio, fin, max_presentes FROM clase WHERE id_clase = ?",
                (id_clase,)).fetchone()

    def presencia_de_clase(self, id_clase):
        """[(id_persona, segundos, primera_vez, ultima_vez), ...] ordenado por ID."""
        with self._sesion() as con:
            return con.execute(
                "SELECT id_persona, segundos, primera_vez, ultima_vez FROM presencia_clase "
                "WHERE id_clase = ? ORDER BY id_persona", (id_clase,)).fetchall()

    def listar_clases_detalle(self, id_aula, limite=200):
        """Como listar_clases, con docente y asignatura:
        [{id, nombre, inicio, fin, max, personas, docente, asignatura}, ...]."""
        with self._sesion() as con:
            filas = con.execute(
                "SELECT c.id_clase, c.nombre, c.inicio, c.fin, c.max_presentes, "
                "       (SELECT COUNT(*) FROM presencia_clase p WHERE p.id_clase = c.id_clase), "
                "       c.docente, c.asignatura "
                "FROM clase c WHERE c.id_aula = ? ORDER BY c.id_clase DESC LIMIT ?", (id_aula, limite)).fetchall()
        claves = ("id", "nombre", "inicio", "fin", "max", "personas", "docente", "asignatura")
        return [dict(zip(claves, f)) for f in filas]

    def datos_extra_clase(self, id_clase):
        """{docente, asignatura, prog_inicio, prog_fin, n_capturas} de una clase."""
        with self._sesion() as con:
            f = con.execute("SELECT docente, asignatura, prog_inicio, prog_fin FROM clase WHERE id_clase = ?",
                            (id_clase,)).fetchone()
            n = con.execute("SELECT COUNT(*) FROM captura_periodica WHERE id_clase = ?", (id_clase,)).fetchone()[0]
        if not f:
            return {}
        return {"docente": f[0], "asignatura": f[1], "prog_inicio": f[2], "prog_fin": f[3], "n_capturas": n}

    def capturas_de_clase(self, id_clase, id_aula, inicio, fin=None):
        """Capturas ligadas a la clase (por id_clase) o, en datos antiguos, tomadas dentro de su horario."""
        with self._sesion() as con:
            return con.execute(
                "SELECT fecha_hora, ruta_foto, n_personas, ids FROM captura_periodica "
                "WHERE id_clase = ? OR (id_clase IS NULL AND id_aula = ? AND fecha_hora >= ? AND fecha_hora <= ?) "
                "ORDER BY fecha_hora", (id_clase, id_aula, inicio, fin or "9999-12-31 23:59:59")).fetchall()

    # ---------- programacion de clases (formulario web) ----------
    def crear_programacion(self, id_aula, docente, asignatura, fecha, hora_inicio, hora_fin):
        """Guarda una clase programada. Devuelve su id."""
        with self._sesion() as con:
            cur = con.execute(
                "INSERT INTO programacion_clase (id_aula, docente, asignatura, fecha, hora_inicio, hora_fin, creado) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (id_aula, docente, asignatura, fecha, hora_inicio, hora_fin, _ahora()))
            return cur.lastrowid

    def programacion_que_se_cruza(self, id_aula, fecha, hora_inicio, hora_fin):
        """Devuelve la programacion (docente, asignatura, inicio, fin) que choca con ese horario, o None."""
        with self._sesion() as con:
            return con.execute(
                "SELECT docente, asignatura, hora_inicio, hora_fin FROM programacion_clase "
                "WHERE id_aula = ? AND fecha = ? AND estado != 'finalizada' AND hora_inicio < ? AND hora_fin > ? "
                "LIMIT 1", (id_aula, fecha, hora_fin, hora_inicio)).fetchone()

    def listar_programaciones(self, id_aula, desde_fecha=None, limite=100):
        """[{id, docente, asignatura, fecha, hora_inicio, hora_fin, estado, id_clase}], la mas proxima primero."""
        with self._sesion() as con:
            filas = con.execute(
                "SELECT id_programacion, docente, asignatura, fecha, hora_inicio, hora_fin, estado, id_clase "
                "FROM programacion_clase WHERE id_aula = ? AND fecha >= ? "
                "ORDER BY fecha, hora_inicio LIMIT ?", (id_aula, desde_fecha or "0000-00-00", limite)).fetchall()
        claves = ("id", "docente", "asignatura", "fecha", "hora_inicio", "hora_fin", "estado", "id_clase")
        return [dict(zip(claves, f)) for f in filas]

    def eliminar_programacion(self, id_programacion):
        """Borra una programacion que aun no se ha iniciado. Devuelve True si se borro."""
        with self._sesion() as con:
            cur = con.execute("DELETE FROM programacion_clase WHERE id_programacion = ? AND estado = 'pendiente'",
                              (id_programacion,))
            return cur.rowcount > 0

    def programacion_vigente(self, id_aula, fecha, hora):
        """Programacion pendiente cuyo horario incluye 'hora' (HH:MM) de 'fecha', o None.
        Devuelve (id, docente, asignatura, hora_inicio, hora_fin)."""
        with self._sesion() as con:
            return con.execute(
                "SELECT id_programacion, docente, asignatura, hora_inicio, hora_fin FROM programacion_clase "
                "WHERE id_aula = ? AND fecha = ? AND estado = 'pendiente' AND hora_inicio <= ? AND hora_fin > ? "
                "ORDER BY hora_inicio LIMIT 1", (id_aula, fecha, hora, hora)).fetchone()

    def marcar_programacion(self, id_programacion, estado, id_clase=None):
        with self._sesion() as con:
            con.execute("UPDATE programacion_clase SET estado = ?, id_clase = COALESCE(?, id_clase) "
                        "WHERE id_programacion = ?", (estado, id_clase, id_programacion))

    def cerrar_programaciones_vigentes(self, id_aula, fecha, hora):
        """Si se termina una clase a mano, el horario que seguia vigente se da por cumplido (para que no reinicie sola)."""
        with self._sesion() as con:
            con.execute("UPDATE programacion_clase SET estado = 'finalizada' WHERE id_aula = ? AND fecha = ? "
                        "AND estado = 'pendiente' AND hora_inicio <= ? AND hora_fin > ?",
                        (id_aula, fecha, hora, hora))

    # ---------- personas identificadas ----------
    def registrar_personas_vistas(self, id_aula, ids):
        ahora = _ahora()
        with self._sesion() as con:
            con.executemany(
                "INSERT INTO persona (id_aula, id_persona, primera_vez, ultima_vez) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(id_aula, id_persona) DO UPDATE SET ultima_vez = excluded.ultima_vez",
                [(id_aula, int(i), ahora, ahora) for i in ids])

    def max_id_persona(self, id_aula):
        """Mayor ID asignado alguna vez en el aula (0 si no hay ninguno)."""
        with self._sesion() as con:
            fila = con.execute("SELECT MAX(id_persona) FROM persona WHERE id_aula = ?", (id_aula,)).fetchone()
        return fila[0] or 0

    def guardar_estado_reid(self, id_aula, texto):
        with self._sesion() as con:
            con.execute(
                "INSERT INTO estado_reid (id_aula, datos, actualizado) VALUES (?, ?, ?) "
                "ON CONFLICT(id_aula) DO UPDATE SET datos = excluded.datos, actualizado = excluded.actualizado",
                (id_aula, texto, _ahora()))

    def cargar_estado_reid(self, id_aula):
        with self._sesion() as con:
            fila = con.execute("SELECT datos FROM estado_reid WHERE id_aula = ?", (id_aula,)).fetchone()
        return fila[0] if fila else None

    def borrar_estado_reid(self, id_aula):
        with self._sesion() as con:
            con.execute("DELETE FROM estado_reid WHERE id_aula = ?", (id_aula,))
            con.execute("DELETE FROM persona WHERE id_aula = ?", (id_aula,))

    # ---------- pagina web: estado en vivo, ordenes y graficas ----------
    def guardar_estado_vivo(self, id_aula, presentes, capacidad, id_clase, datos_json):
        with self._sesion() as con:
            con.execute(
                "INSERT INTO estado_vivo (id_aula, actualizado, presentes, capacidad, id_clase, datos) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(id_aula) DO UPDATE SET actualizado = excluded.actualizado, "
                "presentes = excluded.presentes, capacidad = excluded.capacidad, id_clase = excluded.id_clase, "
                "datos = excluded.datos",
                (id_aula, _ahora(), int(presentes), capacidad, id_clase, datos_json))

    def leer_estado_vivo(self, id_aula):
        """(actualizado, presentes, capacidad, id_clase, datos_json) o None."""
        with self._sesion() as con:
            return con.execute(
                "SELECT actualizado, presentes, capacidad, id_clase, datos FROM estado_vivo WHERE id_aula = ?",
                (id_aula,)).fetchone()

    def enviar_comando(self, id_aula, tipo, nombre=None):
        with self._sesion() as con:
            con.execute("INSERT INTO comando (id_aula, tipo, nombre, creado) VALUES (?, ?, ?, ?)",
                        (id_aula, tipo, nombre, _ahora()))

    def tomar_comando(self, id_aula):
        """Devuelve (tipo, nombre) de la orden pendiente mas antigua y la marca como atendida; None si no hay."""
        with self._sesion() as con:
            fila = con.execute(
                "SELECT id_comando, tipo, nombre FROM comando WHERE id_aula = ? AND atendido = 0 "
                "ORDER BY id_comando LIMIT 1", (id_aula,)).fetchone()
            if not fila:
                return None
            con.execute("UPDATE comando SET atendido = 1 WHERE id_comando = ?", (fila[0],))
            return fila[1], fila[2]

    def registrar_muestra(self, id_clase, presentes):
        with self._sesion() as con:
            con.execute("INSERT INTO muestra_ocupacion (id_clase, momento, presentes) VALUES (?, ?, ?)",
                        (id_clase, _ahora(), int(presentes)))

    def serie_ocupacion(self, id_clase):
        with self._sesion() as con:
            return con.execute("SELECT momento, presentes FROM muestra_ocupacion WHERE id_clase = ? "
                               "ORDER BY momento", (id_clase,)).fetchall()

    def clase_en_curso(self, id_aula):
        with self._sesion() as con:
            return con.execute("SELECT id_clase, nombre, inicio FROM clase WHERE id_aula = ? AND fin IS NULL "
                               "ORDER BY id_clase DESC LIMIT 1", (id_aula,)).fetchone()

    def capturas_entre(self, id_aula, inicio, fin=None):
        """Capturas periodicas tomadas dentro del intervalo [inicio, fin] (fin None = hasta ahora)."""
        with self._sesion() as con:
            return con.execute(
                "SELECT fecha_hora, ruta_foto, n_personas, ids FROM captura_periodica "
                "WHERE id_aula = ? AND fecha_hora >= ? AND fecha_hora <= ? ORDER BY fecha_hora",
                (id_aula, inicio, fin or "9999-12-31 23:59:59")).fetchall()

    def id_aula_de_clase(self, id_clase):
        with self._sesion() as con:
            f = con.execute("SELECT id_aula FROM clase WHERE id_clase = ?", (id_clase,)).fetchone()
        return f[0] if f else None

    # ---------- bitacora de funcionamiento ----------
    def registrar_sistema(self, nivel, mensaje, fps=None, id_aula=None):
        """nivel: 'info', 'aviso' o 'error'."""
        if nivel not in ("info", "aviso", "error"):
            raise ValueError("nivel debe ser 'info', 'aviso' o 'error'")
        with self._sesion() as con:
            con.execute(
                "INSERT INTO registro_sistema (id_aula, fecha_hora, nivel, mensaje, fps) "
                "VALUES (?, ?, ?, ?, ?)", (id_aula, _ahora(), nivel, mensaje, fps))

    def ultimos_registros(self, limite=20):
        """[(fecha_hora, nivel, mensaje, fps), ...], del mas reciente al mas antiguo."""
        with self._sesion() as con:
            return con.execute(
                "SELECT fecha_hora, nivel, mensaje, fps FROM registro_sistema "
                "ORDER BY id_registro DESC LIMIT ?", (limite,)).fetchall()


# ---------- Demostracion ----------
def _ruta_demo():
    """
    Devuelve la ruta de la BD de demostracion. Intenta borrar la anterior; si esta
    abierta en otro programa (por ejemplo un visor de SQLite) y Windows no deja
    borrarla, usa un nombre nuevo con la hora en vez de fallar.
    """
    demo = Path("demo_conteo.db")
    try:
        for sufijo in ("", "-wal", "-shm"):
            Path(str(demo) + sufijo).unlink(missing_ok=True)
        return demo
    except OSError:
        nueva = Path(f"demo_conteo_{datetime.now().strftime('%H%M%S')}.db")
        print(f"AVISO: {demo} esta abierta en otro programa; se usara {nueva}.")
        print("       (Cierre el visor de SQLite para poder borrar la anterior.)\n")
        return nueva


def _demostracion():
    import sys
    print(f"Python {sys.version.split()[0]} | SQLite {sqlite3.sqlite_version}")
    print(f"Carpeta de trabajo: {Path.cwd()}\n")

    demo = _ruta_demo()
    bd = BaseDatos(demo)
    aula = bd.obtener_o_crear_aula("Sala de computo (demo)", capacidad=30)
    bd.registrar_sistema("info", "Sistema iniciado", id_aula=aula)

    hoy = datetime.now().strftime("%Y-%m-%d")
    guion = [("08:05:10", "entrada"), ("08:07:42", "entrada"), ("08:07:44", "entrada"),
             ("09:30:05", "entrada"), ("09:45:30", "salida"), ("10:10:12", "salida")]
    for hora, tipo in guion:
        bd.registrar_evento(aula, tipo, f"{hoy} {hora}")

    print(f"Aforo actual (4 entradas - 2 salidas): {bd.aforo_actual(aula)}")
    print(f"Resumen de hoy (entradas, salidas): {bd.resumen_dia(aula)}")
    print("\nReporte por franja horaria:")
    for franja, e, s in bd.reporte_por_franja(aula, hoy, hoy):
        print(f"  {franja}  entradas={e}  salidas={s}")

    bd.reiniciar_aforo(aula, 0, f"{hoy} 23:59:00")
    print(f"\nTras el reinicio: aforo = {bd.aforo_actual(aula)} "
          f"(el historial se conserva: {len(bd.historial(aula, 100))} eventos)")

    bd.registrar_evento(aula, "entrada")
    bd.registrar_evento(aula, "salida")
    bd.registrar_evento(aula, "salida")  # una salida "de mas": el conteo fallo en algun cruce
    bruto = bd.aforo_bruto(aula)
    print(f"Aforo bruto = {bruto}, aforo mostrado = {bd.aforo_actual(aula)}")
    if bruto < 0:
        bd.registrar_sistema("aviso", f"Aforo calculado negativo ({bruto}); revisar conteo",
                             id_aula=aula)

    print("\nBitacora del sistema:")
    for fecha, nivel, mensaje, fps in bd.ultimos_registros():
        print(f"  {fecha} [{nivel}] {mensaje}")
    print(f"\nBase de datos de demostracion creada en: {demo.resolve()}")
    print("TODO OK: el modulo base_datos.py funciona en este equipo.")


if __name__ == "__main__":
    try:
        _demostracion()
    except Exception:
        import traceback
        print("\n=== ERROR ===")
        traceback.print_exc()
        print("\nCopie TODO este mensaje (desde 'Python ...' hasta aqui) para revisarlo.")
        raise SystemExit(1)