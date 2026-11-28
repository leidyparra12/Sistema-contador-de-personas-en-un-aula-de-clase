"""
Pagina web del sistema de aforo (sin instalar nada: solo Python).

    python servidor_web.py            # solo en este computador: http://localhost:8000
    python servidor_web.py --red      # visible para otros equipos de la red (pide usuario y clave)
    python servidor_web.py --puerto 9000

La pagina lee la misma base de datos que usa seguir_personas.py (conteo.db). Para que muestre datos
en vivo, el programa de la camara debe estar ejecutandose en la misma carpeta.

Desde la pagina se puede ver el aforo en vivo, iniciar y terminar clases, consultar el tiempo de cada
persona, la grafica de ocupacion, las capturas y descargar el reporte de cada clase en CSV.
"""
import argparse
import base64
import csv
import hmac
import io
import json
import mimetypes
import os
import socket
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from base_datos import BaseDatos

RUTA_BD = "conteo.db"
CARPETA_CAPTURAS = Path("capturas_periodicas")
USUARIO = os.environ.get("WEB_USUARIO", "clase")
CLAVE = os.environ.get("WEB_CLAVE", "clase2026")          # cambiela con: set WEB_CLAVE=otra_clave
SEGUNDOS_SIN_SENAL = 10
FORMATO = "%Y-%m-%d %H:%M:%S"
EXIGIR_CLAVE = False
bd = None


def a_fecha(texto):
    try:
        return datetime.strptime(texto, FORMATO)
    except (TypeError, ValueError):
        return None


def duracion_s(inicio, fin):
    a, b = a_fecha(inicio), a_fecha(fin) if fin else datetime.now()
    return int((b - a).total_seconds()) if a and b else 0


def url_captura(ruta):
    """Convierte la ruta guardada en la base de datos en una direccion web segura."""
    partes = Path(str(ruta).replace("\\", "/")).parts
    if CARPETA_CAPTURAS.name in partes:
        partes = partes[partes.index(CARPETA_CAPTURAS.name) + 1:]
    return "/capturas/" + "/".join(partes)


def elegir_aula(consulta):
    aulas = bd.listar_aulas()
    if not aulas:
        return aulas, None
    pedido = consulta.get("aula", [None])[0]
    for a in aulas:
        if pedido and str(a[0]) == pedido:
            return aulas, a
    return aulas, aulas[0]


def api_estado(consulta):
    aulas, aula = elegir_aula(consulta)
    resp = {"aulas": [{"id": a[0], "nombre": a[1], "capacidad": a[2]} for a in aulas], "aula": None}
    if aula is None:
        return resp
    id_aula, nombre, capacidad = aula
    resp["aula"] = {"id": id_aula, "nombre": nombre, "capacidad": capacidad}
    viv = bd.leer_estado_vivo(id_aula)
    edad = None
    resp.update({"conectado": False, "presentes": 0, "capacidad": capacidad, "datos": {}, "clase": None, "serie": []})
    if viv:
        actualizado, presentes, cap, id_clase, datos = viv
        f = a_fecha(actualizado)
        edad = (datetime.now() - f).total_seconds() if f else None
        resp["conectado"] = edad is not None and edad < SEGUNDOS_SIN_SENAL
        resp["presentes"] = presentes if resp["conectado"] else 0
        resp["capacidad"] = cap or capacidad
        try:
            resp["datos"] = json.loads(datos) if datos else {}
        except ValueError:
            resp["datos"] = {}
    resp["edad_s"] = None if edad is None else int(edad)
    clase = bd.clase_en_curso(id_aula)
    if clase:
        extra = bd.datos_extra_clase(clase[0])
        resp["clase"] = {"id": clase[0], "nombre": clase[1], "inicio": clase[2],
                         "duracion_s": duracion_s(clase[2], None), "docente": extra.get("docente"),
                         "asignatura": extra.get("asignatura"), "prog_fin": extra.get("prog_fin")}
        resp["serie"] = [{"t": t, "v": v} for t, v in bd.serie_ocupacion(clase[0])]
    return resp


def api_clases(consulta):
    aulas, aula = elegir_aula(consulta)
    if aula is None:
        return []
    return [{"id": c["id"], "nombre": c["nombre"], "inicio": c["inicio"], "fin": c["fin"],
             "duracion_s": duracion_s(c["inicio"], c["fin"]), "max": c["max"], "personas": c["personas"],
             "docente": c["docente"], "asignatura": c["asignatura"]} for c in bd.listar_clases_detalle(aula[0], 200)]


def api_programaciones(consulta):
    aulas, aula = elegir_aula(consulta)
    if aula is None:
        return []
    return bd.listar_programaciones(aula[0], datetime.now().strftime("%Y-%m-%d"))


def validar_programacion(datos):
    """Devuelve (valores, None) si el formulario es valido o (None, mensaje de error)."""
    docente = " ".join(str(datos.get("docente", "")).split())
    asignatura = " ".join(str(datos.get("asignatura", "")).split())
    fecha, h1, h2 = str(datos.get("fecha", "")), str(datos.get("hora_inicio", "")), str(datos.get("hora_fin", ""))
    if len(docente) < 3 or len(docente) > 80:
        return None, "Escriba el nombre del docente (entre 3 y 80 letras)."
    if len(asignatura) < 3 or len(asignatura) > 80:
        return None, "Escriba el nombre de la asignatura (entre 3 y 80 letras)."
    try:
        dia = datetime.strptime(fecha, "%Y-%m-%d").date()
        t1, t2 = datetime.strptime(h1, "%H:%M").time(), datetime.strptime(h2, "%H:%M").time()
    except ValueError:
        return None, "Revise la fecha y las horas."
    if dia < datetime.now().date():
        return None, "La fecha no puede ser anterior a hoy."
    if t2 <= t1:
        return None, "La hora de fin debe ser posterior a la hora de inicio."
    if dia == datetime.now().date() and t2 <= datetime.now().time().replace(second=0, microsecond=0):
        return None, "Ese horario ya termino hoy. Elija una hora de fin posterior a la actual."
    return (docente, asignatura, fecha, h1, h2), None


def api_clase(id_clase):
    datos = bd.datos_clase(id_clase)
    if not datos:
        return None
    nombre, inicio, fin, mx = datos
    id_aula = bd.id_aula_de_clase(id_clase)
    presencia = [{"id": i, "seg": round(s, 1), "primera": p, "ultima": u}
                 for i, s, p, u in bd.presencia_de_clase(id_clase)]
    capturas = [{"hora": h, "url": url_captura(r), "n": n, "ids": ids}
                for h, r, n, ids in bd.capturas_de_clase(id_clase, id_aula, inicio, fin)]
    extra = bd.datos_extra_clase(id_clase)
    return {"clase": {"id": id_clase, "nombre": nombre, "inicio": inicio, "fin": fin,
                      "duracion_s": duracion_s(inicio, fin), "max": mx, "docente": extra.get("docente"),
                      "asignatura": extra.get("asignatura"), "prog_inicio": extra.get("prog_inicio"),
                      "prog_fin": extra.get("prog_fin")},
            "presencia": presencia, "serie": [{"t": t, "v": v} for t, v in bd.serie_ocupacion(id_clase)],
            "capturas": capturas}


def csv_clase(id_clase):
    d = api_clase(id_clase)
    if d is None:
        return None
    sal = io.StringIO()
    w = csv.writer(sal)
    c = d["clase"]
    w.writerow(["Clase", c["nombre"]])
    w.writerow(["Docente", c["docente"] or "", "Asignatura", c["asignatura"] or ""])
    w.writerow(["Horario programado", c["prog_inicio"] or "", c["prog_fin"] or ""])
    w.writerow(["Inicio real", c["inicio"], "Fin real", c["fin"] or "en curso", "Maximo a la vez", c["max"]])
    w.writerow([])
    w.writerow(["ID", "Segundos en camara", "Tiempo (hh:mm:ss)", "Primera vez", "Ultima vez"])
    for p in d["presencia"]:
        s = int(p["seg"])
        w.writerow([p["id"], p["seg"], f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}", p["primera"], p["ultima"]])
    return ("﻿" + sal.getvalue()).encode("utf-8")        # con BOM para que Excel respete los acentos


class Manejador(BaseHTTPRequestHandler):
    server_version = "Aforo/1.0"

    def log_message(self, formato, *args):                     # sin ruido en la terminal
        pass

    # --- utilidades
    def _autorizado(self):
        if not EXIGIR_CLAVE:
            return True
        cab = self.headers.get("Authorization", "")
        if cab.startswith("Basic "):
            try:
                usuario, _, clave = base64.b64decode(cab[6:]).decode("utf-8").partition(":")
                if hmac.compare_digest(usuario, USUARIO) and hmac.compare_digest(clave, CLAVE):
                    return True
            except Exception:
                pass
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="Aforo"')
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def _enviar(self, codigo, cuerpo, tipo, extra=None):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(cuerpo)

    def _json(self, datos, codigo=200):
        self._enviar(codigo, json.dumps(datos, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    # --- rutas
    def do_GET(self):
        if not self._autorizado():
            return
        url = urlparse(self.path)
        ruta, consulta = unquote(url.path), parse_qs(url.query)
        try:
            if ruta == "/":
                return self._enviar(200, PAGINA.encode("utf-8"), "text/html; charset=utf-8")
            if ruta == "/api/estado":
                return self._json(api_estado(consulta))
            if ruta == "/api/clases":
                return self._json(api_clases(consulta))
            if ruta == "/api/programaciones":
                return self._json(api_programaciones(consulta))
            if ruta.startswith("/api/clase/"):
                resto = ruta[len("/api/clase/"):]
                if resto.endswith(".csv") and resto[:-4].isdigit():
                    cuerpo = csv_clase(int(resto[:-4]))
                    if cuerpo is None:
                        return self._json({"error": "no existe"}, 404)
                    return self._enviar(200, cuerpo, "text/csv; charset=utf-8",
                                        {"Content-Disposition": f'attachment; filename="clase_{resto[:-4]}.csv"'})
                if resto.isdigit():
                    d = api_clase(int(resto))
                    return self._json(d) if d else self._json({"error": "no existe"}, 404)
            if ruta.startswith("/capturas/"):
                base = CARPETA_CAPTURAS.resolve()
                archivo = (base / ruta[len("/capturas/"):]).resolve()
                if base in archivo.parents and archivo.is_file():
                    tipo = mimetypes.guess_type(str(archivo))[0] or "application/octet-stream"
                    return self._enviar(200, archivo.read_bytes(), tipo)
            return self._json({"error": "no encontrado"}, 404)
        except Exception as e:                                  # la pagina no debe tumbar el servidor
            return self._json({"error": str(e)}, 500)

    def do_POST(self):
        if not self._autorizado():
            return
        ruta = urlparse(self.path).path
        if ruta == "/api/programacion":
            return self._post_programacion()
        if ruta == "/api/programacion/eliminar":
            return self._post_eliminar_programacion()
        if ruta != "/api/comando":
            return self._json({"error": "no encontrado"}, 404)
        try:
            largo = int(self.headers.get("Content-Length", 0))
            datos = json.loads(self.rfile.read(min(largo, 10000)) or b"{}")
            tipo = datos.get("tipo")
            if tipo not in ("iniciar_clase", "terminar_clase"):
                return self._json({"error": "orden no valida"}, 400)
            aulas = {str(a[0]) for a in bd.listar_aulas()}
            id_aula = str(datos.get("aula"))
            if id_aula not in aulas:
                return self._json({"error": "aula no valida"}, 400)
            nombre = (datos.get("nombre") or "").strip()[:80] or None
            bd.enviar_comando(int(id_aula), tipo, nombre)
            return self._json({"ok": True})
        except Exception as e:
            return self._json({"error": str(e)}, 500)


def _leer_json(self):
    largo = int(self.headers.get("Content-Length", 0))
    return json.loads(self.rfile.read(min(largo, 10000)) or b"{}")


def _post_programacion(self):
    """Formulario 'Registrar clase': valida y guarda docente, asignatura y horario."""
    try:
        datos = _leer_json(self)
        aulas = {str(a[0]) for a in bd.listar_aulas()}
        id_aula = str(datos.get("aula"))
        if id_aula not in aulas:
            return self._json({"error": "Aula no valida."}, 400)
        valores, error = validar_programacion(datos)
        if error:
            return self._json({"error": error}, 400)
        docente, asignatura, fecha, h1, h2 = valores
        choque = bd.programacion_que_se_cruza(int(id_aula), fecha, h1, h2)
        if choque:
            return self._json({"error": f"Ese horario se cruza con {choque[1]} ({choque[0]}), de {choque[2]} a {choque[3]}."}, 409)
        nuevo = bd.crear_programacion(int(id_aula), docente, asignatura, fecha, h1, h2)
        return self._json({"ok": True, "id": nuevo})
    except Exception as e:
        return self._json({"error": str(e)}, 500)


def _post_eliminar_programacion(self):
    try:
        datos = _leer_json(self)
        ok = str(datos.get("id", "")).isdigit() and bd.eliminar_programacion(int(datos["id"]))
        return self._json({"ok": True}) if ok else self._json({"error": "Solo se pueden eliminar clases que aun no empiezan."}, 400)
    except Exception as e:
        return self._json({"error": str(e)}, 500)


Manejador._post_programacion = _post_programacion
Manejador._post_eliminar_programacion = _post_eliminar_programacion


def ip_local():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main():
    global bd, EXIGIR_CLAVE
    ap = argparse.ArgumentParser(description="Pagina web del sistema de aforo")
    ap.add_argument("--puerto", type=int, default=8000)
    ap.add_argument("--red", action="store_true", help="permite el acceso desde otros equipos (pide usuario y clave)")
    ap.add_argument("--bd", default=RUTA_BD, help="archivo de la base de datos")
    args = ap.parse_args()
    bd = BaseDatos(args.bd)
    EXIGIR_CLAVE = args.red
    host = "0.0.0.0" if args.red else "127.0.0.1"
    try:
        servidor = ThreadingHTTPServer((host, args.puerto), Manejador)
    except OSError as e:
        print(f"No se pudo abrir el puerto {args.puerto}: {e}\nPruebe otro: python servidor_web.py --puerto 9000")
        sys.exit(1)
    print(f"Base de datos: {Path(args.bd).resolve()}")
    print(f"Pagina en este equipo:  http://localhost:{args.puerto}")
    if args.red:
        print(f"Desde otros equipos:    http://{ip_local()}:{args.puerto}")
        print(f"Usuario: {USUARIO}   Clave: {CLAVE}   (para cambiarlos: set WEB_USUARIO=... y set WEB_CLAVE=...)")
        print("Aviso: la conexion no va cifrada; usela solo en una red de confianza.")
    print("Ctrl+C para cerrar.")
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor cerrado.")


PAGINA = r'''<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aforo en vivo</title>
<style>
:root{--bg:#0f0d0c;--bg2:#181513;--card:#1f1b19;--card2:#27221f;--line:#38322e;--txt:#f1efed;--soft:#9a928b;
--acc:#3cc8eb;--ok:#6edc78;--warn:#ffbe00;--bad:#f55050;--r:16px}
*{box-sizing:border-box}html,body{margin:0}
body{font:15px/1.45 "Segoe UI",system-ui,sans-serif;color:var(--txt);min-height:100vh;
background:radial-gradient(1200px 600px at 80% -10%,#1d2b30 0,transparent 60%),radial-gradient(900px 500px at -10% 20%,#241c2b 0,transparent 55%),var(--bg)}
header{display:flex;align-items:center;gap:16px;padding:14px 28px;border-bottom:1px solid var(--line);
background:rgba(15,13,12,.7);backdrop-filter:blur(10px);position:sticky;top:0;z-index:5;flex-wrap:wrap}
.logo{width:34px;height:34px;border-radius:10px;background:linear-gradient(135deg,var(--acc),#6a5cff);display:grid;place-items:center;font-weight:800;color:#06222b}
h1{font-size:18px;margin:0;letter-spacing:.3px}h1 small{display:block;font-weight:400;color:var(--soft);font-size:12px}
.sp{flex:1}select,input,button{font:inherit;color:var(--txt)}
select,input{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 12px;outline:none}
select:focus,input:focus{border-color:var(--acc)}
.pill{display:flex;align-items:center;gap:8px;padding:6px 12px;border-radius:99px;background:var(--card);border:1px solid var(--line);font-size:13px}
.dot{width:9px;height:9px;border-radius:50%;background:var(--bad)}.dot.on{background:var(--ok);box-shadow:0 0 10px var(--ok);animation:p 1.6s infinite}
@keyframes p{50%{opacity:.4}}
nav{display:flex;gap:6px;padding:16px 28px 0}
nav button{background:none;border:0;padding:9px 18px;border-radius:10px;color:var(--soft);cursor:pointer;font-weight:600}
nav button.on{background:var(--card);color:var(--acc);box-shadow:inset 0 -2px 0 var(--acc)}
main{padding:18px 28px 60px;max-width:1280px;margin:auto}
.grid{display:grid;gap:16px}.g3{grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
.card{background:linear-gradient(180deg,var(--card2),var(--card));border:1px solid var(--line);border-radius:var(--r);padding:20px;box-shadow:0 10px 30px rgba(0,0,0,.25)}
.card h2{font-size:12px;letter-spacing:1.4px;text-transform:uppercase;color:var(--soft);margin:0 0 14px;font-weight:600}
.ring{display:flex;align-items:center;gap:20px}.ring svg{width:170px;height:170px;flex:none}
.big{font-size:56px;font-weight:800;line-height:1}.sub{color:var(--soft);font-size:13px}
.kv{display:grid;gap:8px}.kv b{font-size:22px}
.rec{display:inline-flex;align-items:center;gap:8px;color:var(--bad);font-weight:700;letter-spacing:.5px}
.rec i{width:10px;height:10px;border-radius:50%;background:var(--bad);animation:p 1s infinite}
.timer{font-size:34px;font-weight:700;color:var(--warn);font-variant-numeric:tabular-nums;margin:6px 0}
.btn{border:0;border-radius:12px;padding:11px 18px;font-weight:700;cursor:pointer;background:linear-gradient(135deg,var(--acc),#5aa0ff);color:#04202a;transition:.15s}
.btn:hover{filter:brightness(1.1);transform:translateY(-1px)}.btn.red{background:linear-gradient(135deg,#ff6b6b,var(--bad));color:#fff}
.btn.ghost{background:var(--card);color:var(--txt);border:1px solid var(--line)}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}.row input{flex:1;min-width:160px}
table{width:100%;border-collapse:collapse}th{font-size:11px;letter-spacing:1.2px;text-transform:uppercase;color:var(--soft);text-align:left;padding:8px 10px;font-weight:600}
td{padding:11px 10px;border-top:1px solid var(--line)}tr.cl{cursor:pointer;transition:.12s}tr.cl:hover{background:rgba(60,200,235,.07)}
.chip{display:inline-grid;place-items:center;width:30px;height:30px;border-radius:50%;font-weight:800;font-size:13px;color:#101010}
.bar{height:8px;border-radius:9px;background:var(--line);overflow:hidden;min-width:120px}.bar i{display:block;height:100%;border-radius:9px;transition:width .6s}
.tag{padding:3px 10px;border-radius:99px;font-size:12px;font-weight:600}.tag.on{background:rgba(110,220,120,.15);color:var(--ok)}.tag.off{background:#2c2825;color:var(--soft)}
.tag.live{background:rgba(245,80,80,.15);color:var(--bad)}
.shots{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px}
.shots a{display:block;border-radius:12px;overflow:hidden;border:1px solid var(--line);position:relative;background:#000}
.shots img{width:100%;display:block;aspect-ratio:16/9;object-fit:cover;transition:.3s}.shots a:hover img{transform:scale(1.06)}
.shots span{position:absolute;left:0;right:0;bottom:0;padding:18px 10px 6px;font-size:12px;background:linear-gradient(transparent,rgba(0,0,0,.85))}
.fgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px}
.fgrid label{display:block;font-size:12px;letter-spacing:.8px;text-transform:uppercase;color:var(--soft);margin-bottom:6px;font-weight:600}
.fgrid input{width:100%}.chips{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}
.chips button{background:var(--card);border:1px solid var(--line);border-radius:99px;padding:5px 14px;cursor:pointer;font-size:13px}
.chips button:hover{border-color:var(--acc);color:var(--acc)}
.err{color:var(--bad)}.okm{color:var(--ok)}input[type=date],input[type=time]{color-scheme:dark}
.tag.pend{background:rgba(255,190,0,.15);color:var(--warn)}
.empty{color:var(--soft);padding:24px;text-align:center}
.back{margin-bottom:14px}.hide{display:none}
a{color:inherit;text-decoration:none}.btn{display:inline-block}
svg text{fill:var(--soft);font-size:11px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:16px}
.stat{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px}.stat b{display:block;font-size:26px}
@media(max-width:600px){header,nav,main{padding-left:14px;padding-right:14px}.ring{flex-direction:column}}
</style></head><body>
<header>
 <div class="logo">A</div>
 <h1>Aforo en vivo<small id="aulaNombre">Cargando…</small></h1>
 <div class="sp"></div>
 <select id="selAula" title="Aula"></select>
 <div class="pill"><span class="dot" id="dotCam"></span><span id="txtCam">Sin señal</span></div>
 <div class="pill" id="reloj">--:--:--</div>
</header>
<nav><button id="tabVivo" class="on">En vivo</button><button id="tabClases">Clases</button><button id="tabReg">Registrar clase</button></nav>
<main>
<section id="vVivo">
 <div class="grid g3">
  <div class="card"><h2>Personas presentes</h2>
   <div class="ring">
    <svg viewBox="0 0 120 120"><circle cx="60" cy="60" r="50" fill="none" stroke="#38322e" stroke-width="11"/>
     <circle id="arco" cx="60" cy="60" r="50" fill="none" stroke="#6edc78" stroke-width="11" stroke-linecap="round" transform="rotate(-90 60 60)" stroke-dasharray="314" stroke-dashoffset="314" style="transition:stroke-dashoffset .8s,stroke .4s"/>
     <text id="numero" x="60" y="70" text-anchor="middle" style="font-size:38px;font-weight:800;fill:#f1efed">0</text></svg>
    <div class="kv"><div><span class="sub">Ocupación</span><br><b id="pct">0%</b></div>
     <div><span class="sub">Capacidad</span><br><b id="cap">–</b></div></div>
   </div></div>
  <div class="card"><h2>Clase</h2>
   <div id="claseOn" class="hide"><span class="rec"><i></i>CLASE EN CURSO</span>
     <div class="timer" id="timer">00:00:00</div><div id="claseNombre" style="font-weight:600"></div>
     <div class="sub" id="claseMeta" style="margin:6px 0 14px"></div>
     <button class="btn red" id="btnTerminar">Terminar clase</button></div>
   <div id="claseOff"><p class="sub" style="margin-top:0">No hay una clase en curso. Inicie una para medir el tiempo de cada persona frente a la cámara.</p>
     <div class="row"><input id="nombreClase" placeholder="Nombre de la clase (opcional)" maxlength="80"><button class="btn" id="btnIniciar">Iniciar clase</button></div></div>
   <div class="sub" id="msg" style="margin-top:10px;min-height:18px"></div></div>
  <div class="card"><h2>Resumen</h2><div class="stats" style="margin:0">
    <div class="stat"><span class="sub">Máximo a la vez</span><b id="rMax">–</b></div>
    <div class="stat"><span class="sub">Personas vistas</span><b id="rUni">–</b></div>
    <div class="stat"><span class="sub">FPS cámara</span><b id="rFps">–</b></div></div></div>
 </div>
 <div class="card" style="margin-top:16px"><h2>Ocupación de la clase en curso</h2><div id="chartVivo"></div></div>
 <div class="card" style="margin-top:16px"><h2>Personas y tiempo en cámara</h2><div id="listaVivo"></div></div>
</section>
<section id="vReg" class="hide">
 <div class="card"><h2>Registrar una clase</h2>
  <p class="sub" style="margin-top:0">La cámara inicia y termina la clase sola en el horario indicado y guarda las capturas (con fecha y hora) ligadas a este registro. El programa de la cámara debe estar encendido.</p>
  <form id="frm" novalidate>
   <div class="fgrid">
    <div><label for="fDoc">Nombre del docente</label><input id="fDoc" maxlength="80" placeholder="Ej: Ana Pérez" required></div>
    <div><label for="fAsi">Nombre de la asignatura</label><input id="fAsi" maxlength="80" placeholder="Ej: Redes de computadores" required></div>
    <div><label for="fFecha">Fecha</label><input id="fFecha" type="date" required></div>
    <div><label for="fIni">Hora de inicio</label><input id="fIni" type="time" required></div>
    <div><label for="fFin">Hora de fin</label><input id="fFin" type="time" required></div>
   </div>
   <div class="chips"><span class="sub" style="align-self:center">Duración:</span>
    <button type="button" data-min="60">1 h</button><button type="button" data-min="90">1 h 30</button>
    <button type="button" data-min="120">2 h</button><button type="button" data-min="180">3 h</button></div>
   <div class="row"><button class="btn" type="submit">Guardar clase</button><span id="fMsg" class="sub"></span></div>
  </form></div>
 <div class="card" style="margin-top:16px"><h2>Clases programadas</h2><div id="tablaProg"></div></div>
</section>
<section id="vClases" class="hide">
 <div id="lista"><div class="card"><h2>Clases registradas</h2><div id="tablaClases"></div></div></div>
 <div id="detalle" class="hide">
  <button class="btn ghost back" id="btnVolver">← Volver a las clases</button>
  <div class="card"><h2 id="dTitulo">Clase</h2><div class="stats" id="dStats"></div>
   <div class="row" style="margin-bottom:10px"><a class="btn" id="dCsv" href="#">Descargar reporte (CSV)</a></div></div>
  <div class="card" style="margin-top:16px"><h2>Ocupación durante la clase</h2><div id="dChart"></div></div>
  <div class="card" style="margin-top:16px"><h2>Tiempo de cada persona en cámara</h2><div id="dPersonas"></div></div>
  <div class="card" style="margin-top:16px"><h2>Capturas de la clase</h2><div id="dShots"></div></div>
 </div>
</section>
</main>
<script>
const $=s=>document.querySelector(s);
const esc=t=>String(t==null?'':t).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const hms=s=>{s=Math.max(0,Math.floor(s||0));return [s/3600|0,(s%3600)/60|0,s%60].map(v=>String(v).padStart(2,'0')).join(':')};
const colorId=i=>`rgb(${50+(i*29)%200},${50+(i*131)%200},${50+(i*67)%200})`;
let aula=null,clase=null,t0=0,t0local=0;
async function api(u,o){const r=await fetch(u,o);if(!r.ok)throw new Error(r.status);return r.json()}
function grafica(el,serie,max){
  if(!serie||serie.length<2){el.innerHTML='<div class="empty">Todavía no hay suficientes datos para graficar.</div>';return}
  const W=900,H=240,m={l:36,r:12,t:14,b:26};
  const ts=serie.map(p=>new Date(p.t.replace(' ','T')).getTime()),vs=serie.map(p=>p.v);
  const mn=ts[0],mx=ts[ts.length-1]||mn+1,top=Math.max(4,max||0,...vs);
  const X=t=>m.l+(t-mn)/Math.max(1,mx-mn)*(W-m.l-m.r),Y=v=>H-m.b-v/top*(H-m.t-m.b);
  let d='';serie.forEach((p,i)=>d+=(i?'L':'M')+X(ts[i]).toFixed(1)+' '+Y(p.v).toFixed(1));
  const area=d+`L${X(mx)} ${H-m.b}L${X(mn)} ${H-m.b}Z`;
  let g='';for(let k=0;k<=4;k++){const v=top*k/4,y=Y(v);g+=`<line x1="${m.l}" x2="${W-m.r}" y1="${y}" y2="${y}" stroke="#38322e" stroke-dasharray="3 5"/><text x="${m.l-6}" y="${y+4}" text-anchor="end">${Math.round(v)}</text>`}
  let ej='';for(let k=0;k<=4;k++){const t=mn+(mx-mn)*k/4;ej+=`<text x="${X(t)}" y="${H-6}" text-anchor="middle">${new Date(t).toTimeString().slice(0,5)}</text>`}
  const ult=serie.length-1;
  el.innerHTML=`<svg viewBox="0 0 ${W} ${H}" width="100%"><defs><linearGradient id="gr" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3cc8eb" stop-opacity=".55"/><stop offset="1" stop-color="#3cc8eb" stop-opacity="0"/></linearGradient></defs>${g}${ej}
  <path d="${area}" fill="url(#gr)"/><path d="${d}" fill="none" stroke="#3cc8eb" stroke-width="2.5" stroke-linejoin="round"/>
  <circle cx="${X(ts[ult])}" cy="${Y(vs[ult])}" r="5" fill="#fff" stroke="#3cc8eb" stroke-width="2"/></svg>`;
}
function personas(el,lista){
  if(!lista||!lista.length){el.innerHTML='<div class="empty">Nadie ha sido detectado todavía.</div>';return}
  const mayor=Math.max(1,...lista.map(p=>p.seg||0));
  el.innerHTML='<table><tr><th>ID</th><th>Tiempo en cámara</th><th></th><th>Estado</th></tr>'+lista.map(p=>{
    const c=colorId(p.id),vis=p.visible!==false;
    const seg=p.seg==null?'':hms(p.seg),pc=p.seg==null?0:Math.round(100*p.seg/mayor);
    const ext=p.primera?`<span class="sub">${esc(p.primera.slice(11))} → ${esc((p.ultima||'').slice(11))}</span>`:'';
    return `<tr><td><span class="chip" style="background:${c}">${p.id}</span></td><td style="font-variant-numeric:tabular-nums;font-weight:600">${seg} ${ext}</td>
    <td style="width:35%"><div class="bar"><i style="width:${pc}%;background:${c}"></i></div></td>
    <td>${p.visible===undefined?'':`<span class="tag ${vis?'on':'off'}">${vis?'En cámara':'Fuera'}</span>`}</td></tr>`}).join('')+'</table>';
}
async function estado(){
  try{
    const e=await api('/api/estado'+(aula?`?aula=${aula}`:''));
    if(!e.aula){$('#aulaNombre').textContent='Sin aulas registradas';return}
    aula=e.aula.id;$('#aulaNombre').textContent=e.aula.nombre;
    const sel=$('#selAula');if(sel.options.length!==e.aulas.length){sel.innerHTML=e.aulas.map(a=>`<option value="${a.id}">${esc(a.nombre)}</option>`).join('')}sel.value=aula;
    $('#dotCam').className='dot'+(e.conectado?' on':'');
    $('#txtCam').textContent=e.conectado?'Cámara conectada':(e.edad_s==null?'Sin señal (programa no iniciado)':`Sin señal hace ${hms(e.edad_s)}`);
    const cap=e.capacidad||0,n=e.presentes||0,f=cap?Math.min(1,n/cap):0;
    $('#numero').textContent=n;$('#cap').textContent=cap||'–';$('#pct').textContent=cap?Math.round(100*n/cap)+'%':'–';
    const arco=$('#arco');arco.style.strokeDashoffset=314*(1-f);arco.style.stroke=f<.7?'#6edc78':f<.9?'#ffbe00':'#f55050';
    const d=e.datos||{};
    $('#rMax').textContent=d.maximo==null?'–':d.maximo;$('#rUni').textContent=d.unicos==null?'–':d.unicos;$('#rFps').textContent=d.fps==null?'–':d.fps;
    clase=e.clase;
    $('#claseOn').classList.toggle('hide',!clase);$('#claseOff').classList.toggle('hide',!!clase);
    if(clase){t0=clase.duracion_s;t0local=Date.now();$('#claseNombre').textContent=(clase.asignatura||clase.nombre)+(clase.docente?' · Prof. '+clase.docente:'');$('#claseMeta').textContent='Inicio: '+clase.inicio}
    personas($('#listaVivo'),d.personas||[]);
    grafica($('#chartVivo'),e.serie,cap);
  }catch(x){$('#dotCam').className='dot';$('#txtCam').textContent='Servidor no responde'}
}
async function orden(tipo){
  const nombre=$('#nombreClase').value;
  try{await api('/api/comando',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({aula,tipo,nombre})});
    $('#msg').textContent='Orden enviada a la cámara…';$('#nombreClase').value='';setTimeout(()=>{$('#msg').textContent='';estado()},2500)}
  catch(x){$('#msg').textContent='No se pudo enviar la orden.'}
}
async function clases(){
  const lista=await api('/api/clases'+(aula?`?aula=${aula}`:''));
  const el=$('#tablaClases');
  if(!lista.length){el.innerHTML='<div class="empty">Todavía no hay clases registradas.</div>';return}
  el.innerHTML='<table><tr><th>N.º</th><th>Asignatura</th><th>Docente</th><th>Inicio</th><th>Duración</th><th>Personas</th><th>Máx. a la vez</th><th></th></tr>'+lista.map(c=>
   `<tr class="cl" data-id="${c.id}"><td>${c.id}</td><td style="font-weight:600">${esc(c.asignatura||c.nombre)}</td><td>${esc(c.docente||'–')}</td><td>${esc(c.inicio)}</td><td>${hms(c.duracion_s)}</td><td>${c.personas}</td><td>${c.max}</td>
   <td><span class="tag ${c.fin?'off':'live'}">${c.fin?'Terminada':'En curso'}</span></td></tr>`).join('')+'</table>';
  el.querySelectorAll('tr.cl').forEach(tr=>tr.onclick=()=>detalle(tr.dataset.id));
}
const hoy=()=>{const d=new Date();return d.getFullYear()+'-'+String(d.getMonth()+1).padStart(2,'0')+'-'+String(d.getDate()).padStart(2,'0')};
function iniciarForm(){if(!$('#fFecha').value)$('#fFecha').value=hoy();$('#fFecha').min=hoy()}
function sumar(h,min){const[a,b]=h.split(':').map(Number),t=a*60+b+min;return t>=1440?null:String(t/60|0).padStart(2,'0')+':'+String(t%60).padStart(2,'0')}
document.querySelectorAll('.chips button').forEach(b=>b.onclick=()=>{const i=$('#fIni').value;if(!i){$('#fMsg').className='sub err';$('#fMsg').textContent='Primero elija la hora de inicio.';return}
  const f=sumar(i,+b.dataset.min);if(!f){$('#fMsg').className='sub err';$('#fMsg').textContent='Esa duración pasa de la medianoche.';return}$('#fFin').value=f;$('#fMsg').textContent=''});
$('#frm').onsubmit=async ev=>{ev.preventDefault();const m=$('#fMsg');m.className='sub';m.textContent='Guardando…';
  const cuerpo={aula,docente:$('#fDoc').value,asignatura:$('#fAsi').value,fecha:$('#fFecha').value,hora_inicio:$('#fIni').value,hora_fin:$('#fFin').value};
  if(!cuerpo.fecha||!cuerpo.hora_inicio||!cuerpo.hora_fin){m.className='sub err';m.textContent='Complete la fecha y las horas.';return}
  try{const r=await fetch('/api/programacion',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(cuerpo)});const j=await r.json();
    if(!r.ok){m.className='sub err';m.textContent=j.error||'No se pudo guardar.';return}
    m.className='sub okm';m.textContent='Clase guardada. La cámara la iniciará a la hora indicada.';$('#fDoc').value='';$('#fAsi').value='';$('#fIni').value='';$('#fFin').value='';programadas()}
  catch(x){m.className='sub err';m.textContent='No se pudo conectar con el servidor.'}};
const ETQ={pendiente:['pend','Pendiente'],en_curso:['live','En curso'],finalizada:['off','Finalizada']};
async function programadas(){
  const l=await api('/api/programaciones'+(aula?`?aula=${aula}`:'')),el=$('#tablaProg');
  if(!l.length){el.innerHTML='<div class="empty">No hay clases programadas.</div>';return}
  el.innerHTML='<table><tr><th>Fecha</th><th>Horario</th><th>Asignatura</th><th>Docente</th><th>Estado</th><th></th></tr>'+l.map(p=>{const e=ETQ[p.estado]||['off',p.estado];
   return `<tr><td>${esc(p.fecha)}</td><td>${esc(p.hora_inicio)} – ${esc(p.hora_fin)}</td><td style="font-weight:600">${esc(p.asignatura)}</td><td>${esc(p.docente)}</td><td><span class="tag ${e[0]}">${e[1]}</span></td>
   <td>${p.estado==='pendiente'?`<button class="btn ghost" data-del="${p.id}">Eliminar</button>`:''}</td></tr>`}).join('')+'</table>';
  el.querySelectorAll('[data-del]').forEach(b=>b.onclick=async()=>{if(!confirm('¿Eliminar esta clase programada?'))return;
    await api('/api/programacion/eliminar',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:b.dataset.del})}).catch(()=>{});programadas()})}
async function detalle(id){
  const d=await api('/api/clase/'+id),c=d.clase;
  $('#lista').classList.add('hide');$('#detalle').classList.remove('hide');
  $('#dTitulo').textContent='Clase '+c.id+' · '+(c.asignatura||c.nombre)+(c.docente?' · Prof. '+c.docente:'');
  $('#dStats').innerHTML=[...(c.prog_inicio?[['Horario programado',c.prog_inicio.slice(11,16)+' – '+(c.prog_fin||'').slice(11,16)]]:[]),['Inicio',c.inicio.slice(5,16)],['Fin',c.fin?c.fin.slice(11,16):'en curso'],['Duración',hms(c.duracion_s)],['Personas',d.presencia.length],['Máx. a la vez',c.max]]
    .map(([a,b])=>`<div class="stat"><span class="sub">${a}</span><b>${esc(b)}</b></div>`).join('');
  $('#dCsv').href='/api/clase/'+id+'.csv';
  grafica($('#dChart'),d.serie,c.max);personas($('#dPersonas'),d.presencia);
  $('#dShots').innerHTML=d.capturas.length?'<div class="shots">'+d.capturas.map(s=>`<a href="${esc(s.url)}" target="_blank"><img loading="lazy" src="${esc(s.url)}"><span>${esc(s.hora.slice(11))} · ${s.n} persona${s.n==1?'':'s'}</span></a>`).join('')+'</div>'
    :'<div class="empty">No se tomaron capturas durante esta clase.</div>';
}
function pestana(v){$('#vVivo').classList.toggle('hide',v!=='vivo');$('#vClases').classList.toggle('hide',v!=='clases');$('#vReg').classList.toggle('hide',v!=='reg');$('#tabReg').classList.toggle('on',v==='reg');
  $('#tabVivo').classList.toggle('on',v==='vivo');$('#tabClases').classList.toggle('on',v==='clases');
  if(v==='clases'){$('#detalle').classList.add('hide');$('#lista').classList.remove('hide');clases()}if(v==='reg'){iniciarForm();programadas()}}
$('#tabVivo').onclick=()=>pestana('vivo');$('#tabClases').onclick=()=>pestana('clases');$('#tabReg').onclick=()=>pestana('reg');
$('#btnVolver').onclick=()=>{$('#detalle').classList.add('hide');$('#lista').classList.remove('hide');clases()};
$('#btnIniciar').onclick=()=>orden('iniciar_clase');$('#btnTerminar').onclick=()=>{if(confirm('¿Terminar la clase en curso?'))orden('terminar_clase')};
$('#selAula').onchange=e=>{aula=e.target.value;estado()};
setInterval(()=>{$('#reloj').textContent=new Date().toTimeString().slice(0,8);if(clase)$('#timer').textContent=hms(t0+(Date.now()-t0local)/1000)},500);
if(location.hash==='#reg')pestana('reg');
estado();setInterval(estado,2000);
</script></body></html>'''

if __name__ == "__main__":
    main()