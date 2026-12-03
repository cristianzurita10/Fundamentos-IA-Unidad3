"""Perceptrón binario con NumPy, seguimiento por época y demostración con XOR."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Epoca:
    numero: int
    pesos: tuple[float, ...]
    sesgo: float
    actualizaciones: int
    errores: int


class Perceptron:
    """Actualiza por observación y se detiene al clasificar todo el entrenamiento."""

    def __init__(self, tasa=0.1, max_epocas=30, semilla=42):
        if not np.isfinite(tasa) or tasa <= 0:
            raise ValueError("La tasa debe ser finita y positiva.")
        if (isinstance(max_epocas, (bool, np.bool_))
                or not isinstance(max_epocas, (int, np.integer)) or max_epocas < 1):
            raise ValueError("max_epocas debe ser un entero positivo.")
        self.tasa = tasa
        self.max_epocas = max_epocas
        self.semilla = semilla

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or X.size == 0 or not np.isfinite(X).all():
            raise ValueError("X debe ser una matriz no vacía de características finitas.")
        if y.shape != (len(X),) or not np.isin(y, (0, 1)).all():
            raise ValueError("Cada fila debe tener una etiqueta binaria 0 o 1.")
        y = y.astype(int)
        rng = np.random.default_rng(self.semilla)
        self.pesos_ = np.zeros(X.shape[1])
        self.sesgo_ = 0.0
        self.historial_ = []

        for numero in range(1, self.max_epocas + 1):
            actualizaciones = 0
            for indice in rng.permutation(len(X)):
                fila = X[indice]
                pred = int(fila @ self.pesos_ + self.sesgo_ >= 0)
                error = y[indice] - pred
                if error:
                    ajuste = self.tasa * error
                    self.pesos_ += ajuste * fila
                    self.sesgo_ += ajuste
                    actualizaciones += 1

            errores = int(np.count_nonzero(self.predict(X) != y))
            self.historial_.append(Epoca(numero, tuple(self.pesos_), float(self.sesgo_),
                                        actualizaciones, errores))
            if errores == 0:
                break
        return self

    def decision_function(self, X):
        if not hasattr(self, "pesos_"):
            raise RuntimeError("Entrena el perceptrón con fit antes de predecir.")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(self.pesos_) or not np.isfinite(X).all():
            raise ValueError("X debe tener las mismas características finitas que el entrenamiento.")
        return X @ self.pesos_ + self.sesgo_

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


def generar_datasets(semilla=42):
    """Genera dos grupos con margen positivo y los cuatro vértices de XOR."""
    rng = np.random.default_rng(semilla)
    X = rng.uniform(-2, 2, size=(500, 2))
    puntaje = X @ np.array([0.8, -0.55]) + 0.2
    con_margen = np.abs(puntaje) > 0.25
    X_xor = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=float)
    return {
        "Linealmente separable": (X[con_margen][:80], (puntaje[con_margen][:80] > 0).astype(int)),
        "XOR": (X_xor, np.array([0, 1, 1, 0])),
    }


def graficar_experimentos(datasets, modelos, salida):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    colores = ("#245888", "#a74827")
    fig, ejes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for (frontera, curva), (nombre, (X, y)) in zip(ejes, datasets.items()):
        modelo = modelos[nombre]
        margen = 0.35
        minimo, maximo = X.min(axis=0) - margen, X.max(axis=0) + margen
        xx, yy = np.meshgrid(*(np.linspace(a, b, 130) for a, b in zip(minimo, maximo)))
        puntajes = modelo.decision_function(np.column_stack((xx.ravel(), yy.ravel()))).reshape(xx.shape)
        frontera.contourf(xx, yy, (puntajes >= 0).astype(int), levels=(-0.5, 0.5, 1.5),
                          colors=colores, alpha=0.15)
        if puntajes.min() < 0 < puntajes.max():
            frontera.contour(xx, yy, puntajes, levels=[0], colors="#202632", linewidths=1.6)
        else:
            frontera.text(0.03, 0.03, "Predicción constante en el plano mostrado",
                          transform=frontera.transAxes, fontsize=9)
        for clase, color in enumerate(colores):
            frontera.scatter(*X[y == clase].T, color=color, label=f"Clase {clase}",
                             s=31, edgecolors="white", linewidths=0.4)
        errores = modelo.predict(X) != y
        if errores.any():
            frontera.scatter(*X[errores].T, marker="x", color="#202632", s=72, label="Error final")
        frontera.legend(loc="center left" if nombre == "XOR" else "upper right")
        frontera.set(title=f"{nombre} · frontera final", xlabel="x₁", ylabel="x₂")

        epocas = [fila.numero for fila in modelo.historial_]
        errores_por_epoca = [fila.errores for fila in modelo.historial_]
        actualizaciones = [fila.actualizaciones for fila in modelo.historial_]
        curva.plot(epocas, errores_por_epoca, "o-", markersize=4,
                   color=colores[0], label="Errores al terminar la época")
        curva.plot(epocas, actualizaciones, "s--", markersize=3,
                   color=colores[1], label="Actualizaciones durante la época")
        curva.set(title=f"{nombre} · errores de entrenamiento", xlabel="Época", ylabel="Observaciones",
                  ylim=(0, max(max(errores_por_epoca), max(actualizaciones)) + 1.4),
                  xlim=(0.75, max(epocas) + 0.4))
        curva.yaxis.set_major_locator(MaxNLocator(integer=True))
        if len(epocas) <= 10:
            curva.set_xticks(epocas)
        curva.grid(alpha=0.2)
        curva.legend(loc="upper right")
    fig.suptitle("Perceptrón simple · convergencia y límite lineal", fontsize=15)
    fig.savefig(salida / "frontera_y_errores_perceptron.png", dpi=170)
    plt.close(fig)


def ejecutar_experimento(salida, semilla=42):
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    datasets = generar_datasets(semilla)
    modelos = {}
    with (salida / "historial_perceptron.csv").open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(("dataset", "epoca", "peso_x1", "peso_x2", "sesgo", "actualizaciones", "errores"))
        for nombre, (X, y) in datasets.items():
            modelo = Perceptron(semilla=semilla).fit(X, y)
            modelos[nombre] = modelo
            for fila in modelo.historial_:
                escritor.writerow((nombre, fila.numero, *fila.pesos, fila.sesgo, fila.actualizaciones, fila.errores))
            ultima = modelo.historial_[-1]
            print(f"{nombre} · {ultima.numero} épocas · {ultima.errores}/{len(X)} errores finales · "
                  f"pesos={np.round(ultima.pesos, 4)} · sesgo={ultima.sesgo:.4f}")
    graficar_experimentos(datasets, modelos, salida)
    return modelos


def main():
    import matplotlib

    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=Path(__file__).parent / "resultados" / "perceptron")
    args = parser.parse_args()
    ejecutar_experimento(args.salida)


if __name__ == "__main__":
    main()
