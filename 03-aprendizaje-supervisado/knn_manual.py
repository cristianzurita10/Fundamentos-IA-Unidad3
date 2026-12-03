"""K-NN con NumPy y comparación reproducible de tres métricas de distancia."""

import argparse
import csv
from pathlib import Path

import numpy as np


class KNNManual:
    """Clasificador por mayoría, con desempate a favor de la clase más cercana."""

    def __init__(self, k=7, distancia="euclidiana", p=3):
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k debe ser un entero positivo.")
        if distancia not in ("euclidiana", "manhattan", "minkowski"):
            raise ValueError("Distancia desconocida.")
        if distancia == "minkowski" and (not np.isfinite(p) or p < 1):
            raise ValueError("Minkowski requiere p finito y mayor o igual que 1.")
        self.k = k
        self.distancia = distancia
        self.p = p

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or X.shape[1] == 0 or not np.isfinite(X).all():
            raise ValueError("X debe ser una matriz finita con al menos una característica.")
        if y.shape != (len(X),) or len(X) < self.k:
            raise ValueError("Se requiere una etiqueta por fila y al menos k muestras.")
        self.X_entrenamiento_ = X.copy()
        self.clases_, self.etiquetas_ = np.unique(y, return_inverse=True)
        return self

    def distancias_a(self, punto):
        """Devuelve las distancias del punto a todas las observaciones de entrenamiento."""
        if not hasattr(self, "X_entrenamiento_"):
            raise RuntimeError("Entrena el clasificador con fit antes de consultar distancias.")
        punto = np.asarray(punto, dtype=float)
        if punto.shape != (self.X_entrenamiento_.shape[1],) or not np.isfinite(punto).all():
            raise ValueError("El punto debe tener las mismas características finitas que X.")
        diferencias = np.abs(self.X_entrenamiento_ - punto)
        if self.distancia == "manhattan":
            return diferencias.sum(axis=1)
        if self.distancia == "euclidiana":
            return np.hypot.reduce(diferencias, axis=1)
        escala = diferencias.max(axis=1, keepdims=True)
        normalizadas = np.divide(diferencias, escala, out=np.zeros_like(diferencias), where=escala != 0)
        return escala[:, 0] * np.power(np.power(normalizadas, self.p).sum(axis=1), 1 / self.p)

    def predict(self, X):
        if not hasattr(self, "X_entrenamiento_"):
            raise RuntimeError("Entrena el clasificador con fit antes de predecir.")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.X_entrenamiento_.shape[1]:
            raise ValueError("X debe tener las mismas características que el entrenamiento.")
        ganadores = np.empty(len(X), dtype=int)
        for indice, punto in enumerate(X):
            vecinos = np.argsort(self.distancias_a(punto), kind="stable")[: self.k]
            clases_vecinas = self.etiquetas_[vecinos]
            votos = np.bincount(clases_vecinas, minlength=len(self.clases_))
            ganadores[indice] = clases_vecinas[np.argmax(votos[clases_vecinas])]
        return self.clases_[ganadores]


def graficar_comparacion(modelos, resultados, X_ent, X_prueba, y_prueba, destino):
    from matplotlib.colors import ListedColormap
    import matplotlib.pyplot as plt

    puntos = np.vstack((X_ent, X_prueba))
    inferior, superior = puntos.min(axis=0) - 0.25, puntos.max(axis=0) + 0.25
    xx, yy = np.meshgrid(*(np.linspace(a, b, 150) for a, b in zip(inferior, superior)))
    rejilla = np.column_stack((xx.ravel(), yy.ravel()))
    colores = ("#245888", "#a74827")
    fig, ejes = plt.subplots(1, len(modelos), figsize=(13, 4.3), sharex=True, sharey=True,
                            layout="constrained")
    for eje, (nombre, modelo) in zip(ejes, modelos.items()):
        pred = modelo.predict(rejilla).reshape(xx.shape)
        eje.contourf(xx, yy, pred, levels=(-0.5, 0.5, 1.5),
                     cmap=ListedColormap(colores), alpha=0.18)
        for clase, color in enumerate(colores):
            eje.scatter(*X_prueba[y_prueba == clase].T, s=20, c=color, label=f"Clase {clase}",
                        edgecolors="white", linewidths=0.28)
        fila = resultados[nombre]
        eje.set(title=f"{nombre.capitalize()}  |  exactitud {fila['accuracy']:.1%}", xlabel="x₁")
    ejes[0].set_ylabel("x₂")
    ejes[0].legend(title="Datos de prueba", loc="lower left")
    fig.suptitle("Regiones de decisión · K-NN con dos lunas solapadas", fontsize=15)
    fig.savefig(destino, dpi=170)
    plt.close(fig)


def ejecutar_experimento(salida, semilla=42):
    from sklearn.datasets import make_moons
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import train_test_split

    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    X, y = make_moons(n_samples=600, noise=0.30, random_state=semilla)
    X_ent, X_prueba, y_ent, y_prueba = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=semilla
    )
    modelos = {}
    resultados = {}
    for nombre, exponente in (("euclidiana", 2), ("manhattan", 1), ("minkowski", 3)):
        modelo = KNNManual(k=7, distancia=nombre, p=exponente).fit(X_ent, y_ent)
        pred = modelo.predict(X_prueba)
        matriz = confusion_matrix(y_prueba, pred, labels=[0, 1])
        modelos[nombre] = modelo
        resultados[nombre] = {
            "distancia": nombre,
            "k": modelo.k,
            "p": exponente,
            "accuracy": accuracy_score(y_prueba, pred),
            "f1_macro": f1_score(y_prueba, pred, average="macro"),
            "real_0_pred_0": matriz[0, 0],
            "real_0_pred_1": matriz[0, 1],
            "real_1_pred_0": matriz[1, 0],
            "real_1_pred_1": matriz[1, 1],
        }
        fila = resultados[nombre]
        print(f"{nombre} (p={fila['p']}) · accuracy={fila['accuracy']:.4f} · F1 macro={fila['f1_macro']:.4f}")
        print(f"Matriz de confusión (filas reales, columnas predichas):\n{matriz}")

    with (salida / "metricas_knn_manual.csv").open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=next(iter(resultados.values())).keys())
        escritor.writeheader()
        escritor.writerows(resultados.values())
    graficar_comparacion(modelos, resultados, X_ent, X_prueba, y_prueba,
                         salida / "regiones_knn_manual.png")
    return resultados


def main():
    import matplotlib

    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=Path(__file__).parent / "resultados" / "knn_manual")
    args = parser.parse_args()
    ejecutar_experimento(args.salida)


if __name__ == "__main__":
    main()
