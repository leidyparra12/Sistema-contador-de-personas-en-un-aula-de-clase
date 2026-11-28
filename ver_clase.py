"""
Registro de clases guardado en la base de datos.

Uso:
    python ver_clases.py              # lista de clases
    python ver_clases.py 3            # detalle de la clase 3: tiempo de cada persona en camara
    python ver_clases.py pruebas      # lo mismo, pero con la base de datos de pruebas (conteo_pruebas.db)
    python ver_clases.py 3 otra.db    # detalle de la clase 3 de otra base de datos
"""
import sys
from datetime import datetime
from pathlib import Path

from base_datos import BaseDatos

args = sys.argv[1:]
ruta = "conteo.db"
numero = None
for a in args:
    if a.isdigit():
        numero = int(a)
    elif a.lower() == "pruebas":
        ruta = "conteo_pruebas.db"
    else:
        ruta = a

if not Path(ruta).exists():
    print(f"No existe {ruta}. Ejecute primero python seguir_personas.py y pulse c para iniciar una clase.")
    sys.exit(1)

FORMATO = "%Y-%m-%d %H:%M:%S"


def hms(segundos):
    s = int(segundos)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def duracion(inicio, fin):
    if not fin:
        return "en curso"
    return hms((datetime.strptime(fin, FORMATO) - datetime.strptime(inicio, FORMATO)).total_seconds())


bd = BaseDatos(ruta)

if numero is None:
    hay = False
    for id_aula, nombre, capacidad in bd.listar_aulas():
        clases = bd.listar_clases(id_aula, 30)
        if not clases:
            continue
        hay = True
        print(f"=== {nombre} ===")
        print(f"{'N.':>3}  {'Clase':<26} {'Inicio':<19}  {'Duracion':<9} {'Personas':>8} {'Max a la vez':>12}")
        for id_clase, n, inicio, fin, mx, personas in clases:
            print(f"{id_clase:>3}  {n[:26]:<26} {inicio:<19}  {duracion(inicio, fin):<9} {personas:>8} {mx:>12}")
        print()
    if not hay:
        print("Todavia no hay clases registradas. En seguir_personas.py pulse c para iniciar una.")
    else:
        print("Para ver el tiempo de cada persona: python ver_clases.py <numero de clase>")
else:
    datos = bd.datos_clase(numero)
    if not datos:
        print(f"No existe la clase {numero}.")
        sys.exit(1)
    nombre, inicio, fin, mx = datos
    print(f"Clase {numero}: {nombre}")
    print(f"Inicio: {inicio}   Fin: {fin or 'en curso'}   Duracion: {duracion(inicio, fin)}")
    print(f"Maximo de personas a la vez: {mx}\n")
    filas = bd.presencia_de_clase(numero)
    print(f"{'ID':>4}  {'Tiempo en camara':<17} {'Primera vez':<19}  {'Ultima vez':<19}")
    for id_p, seg, primera, ultima in filas:
        print(f"{id_p:>4}  {hms(seg):<17} {primera or '':<19}  {ultima or '':<19}")
    print(f"\nPersonas distintas en la clase: {len(filas)}")