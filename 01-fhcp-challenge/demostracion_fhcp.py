"""Búsqueda de un ciclo hamiltoniano mediante recocido simulado."""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import random


@dataclass(frozen=True)
class Grafo:
    orden: int
    aristas: frozenset[tuple[int, int]]


def arista(a, b):
    return (min(a, b), max(a, b))


def leer_hcp(ruta):
    """Lee el subconjunto TSPLIB HCP con aristas no dirigidas en EDGE_DATA_SECTION."""
    cabecera = {}
    datos = []
    seccion = False
    for linea in Path(ruta).read_text(encoding="utf-8-sig").splitlines():
        linea = linea.strip()
        if linea == "EDGE_DATA_SECTION":
            seccion = True
        elif linea in ("-1", "EOF"):
            break
        elif seccion and linea:
            datos.append(linea)
        elif ":" in linea:
            clave, valor = linea.split(":", 1)
            cabecera[clave.strip()] = valor.strip()
    if not seccion or cabecera.get("EDGE_DATA_FORMAT") != "EDGE_LIST":
        raise ValueError("Se requiere EDGE_DATA_FORMAT: EDGE_LIST y EDGE_DATA_SECTION.")
    orden = int(cabecera.get("DIMENSION", "0"))
    if orden < 3:
        raise ValueError("DIMENSION debe ser al menos 3.")
    aristas = set()
    for linea in datos:
        a, b = map(int, linea.split())
        if a == b or not (1 <= a <= orden and 1 <= b <= orden):
            raise ValueError(f"Arista inválida: {a} {b}.")
        aristas.add(arista(a, b))
    return Grafo(orden, frozenset(aristas))


def aristas_ciclo(ruta):
    return [arista(ruta[i - 1], ruta[i]) for i in range(len(ruta))]


def penalizacion(grafo, ruta):
    if len(ruta) != grafo.orden or set(ruta) != set(range(1, grafo.orden + 1)):
        raise ValueError("La ruta debe visitar cada vértice exactamente una vez.")
    return sum(par not in grafo.aristas for par in aristas_ciclo(ruta))


def recocido(grafo, iteraciones=12000, semilla=42):
    """Minimiza aristas ausentes con vecinos que invierten un segmento de la ruta."""
    if iteraciones < 1:
        raise ValueError("Se requiere al menos una iteración.")
    rng = random.Random(semilla)
    actual = list(range(1, grafo.orden + 1))
    rng.shuffle(actual)
    costo = penalizacion(grafo, actual)
    mejor = actual.copy()
    historial = [costo]
    for paso in range(iteraciones):
        if historial[-1] == 0:
            break
        i, j = sorted(rng.sample(range(grafo.orden), 2))
        candidato = actual[:i] + actual[i:j + 1][::-1] + actual[j + 1:]
        costo_candidato = penalizacion(grafo, candidato)
        temperatura = 2.5 * (0.04 / 2.5) ** (paso / max(1, iteraciones - 1))
        delta = costo_candidato - costo
        if delta <= 0 or rng.random() < math.exp(-delta / temperatura):
            actual, costo = candidato, costo_candidato
        if costo < historial[-1]:
            mejor = actual.copy()
        historial.append(min(costo, historial[-1]))
    return mejor, historial


def graficar(grafo, ruta, historial, destino):
    import matplotlib.pyplot as plt

    fig, (red, curva) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    posiciones = {
        nodo: (math.cos(2 * math.pi * i / grafo.orden), math.sin(2 * math.pi * i / grafo.orden))
        for i, nodo in enumerate(ruta)
    }
    recorrido = set(aristas_ciclo(ruta))
    for a, b in sorted(grafo.aristas - recorrido):
        red.plot(*zip(posiciones[a], posiciones[b]), color="#d9dee7", linewidth=0.9)
    for a, b in sorted(recorrido):
        existente = (a, b) in grafo.aristas
        red.plot(*zip(posiciones[a], posiciones[b]), color="#245888" if existente else "#a74827",
                 linestyle="-" if existente else "--", linewidth=2)
    for nodo, (x, y) in posiciones.items():
        red.scatter(x, y, color="#245888", s=235, zorder=3)
        red.text(x, y, str(nodo), color="white", ha="center", va="center", fontsize=8, zorder=4)
    red.set(title="Mejor recorrido cerrado", aspect="equal", xlim=(-1.15, 1.15), ylim=(-1.15, 1.15))
    red.axis("off")
    curva.step(range(len(historial)), historial, where="post", color="#245888")
    curva.set(title="Progreso del recocido simulado", xlabel="Iteración", ylabel="Menor número de aristas ausentes")
    curva.grid(alpha=0.22)
    fig.savefig(destino, dpi=170)
    plt.close(fig)


def main():
    import matplotlib

    matplotlib.use("Agg")
    base = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instancia", nargs="?", type=Path, default=base / "instancias_demo" / "ciclo12.hcp")
    parser.add_argument("--salida", type=Path, default=base / "resultados_demo")
    parser.add_argument("--iteraciones", type=int, default=12000)
    parser.add_argument("--semilla", type=int, default=42)
    args = parser.parse_args()
    grafo = leer_hcp(args.instancia)
    ruta, historial = recocido(grafo, args.iteraciones, args.semilla)
    args.salida.mkdir(parents=True, exist_ok=True)
    resumen = (
        f"Instancia: {args.instancia.name}\nSemilla: {args.semilla}\n"
        f"Iteraciones realizadas: {len(historial) - 1}\n"
        f"Aristas ausentes iniciales: {historial[0]}\nAristas ausentes finales: {historial[-1]}\n"
        f"Ciclo hamiltoniano encontrado: {'sí' if historial[-1] == 0 else 'no'}\n"
        f"Recorrido: {' → '.join(map(str, ruta + ruta[:1]))}\n"
    )
    (args.salida / "resumen_fhcp.txt").write_text(resumen, encoding="utf-8")
    graficar(grafo, ruta, historial, args.salida / "recocido_fhcp.png")
    print(resumen, end="")


if __name__ == "__main__":
    main()
