"""Comparación de un Árbol de Decisión y un Random Forest con Wine."""

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree


PROFUNDIDADES = (1, 2, 3, 4, 6, None)
ARBOL = "Árbol de decisión"
BOSQUE = "Random Forest"


def evaluar_profundidades(X, y, semilla=42):
    """Evalúa y selecciona profundidades usando exclusivamente el entrenamiento."""
    validacion = StratifiedKFold(n_splits=5, shuffle=True, random_state=semilla)
    candidatos = {
        ARBOL: DecisionTreeClassifier(random_state=semilla),
        BOSQUE: RandomForestClassifier(n_estimators=100, random_state=semilla),
    }
    resultados = []
    mejores = {}
    for nombre, modelo in candidatos.items():
        filas = []
        for profundidad in PROFUNDIDADES:
            modelo.set_params(max_depth=profundidad)
            scores = cross_validate(modelo, X, y, cv=validacion, scoring=("accuracy", "f1_macro"),
                                    error_score="raise")
            filas.append({
                "modelo": nombre,
                "profundidad": profundidad,
                "accuracy_cv": scores["test_accuracy"].mean(),
                "accuracy_std": scores["test_accuracy"].std(),
                "f1_macro_cv": scores["test_f1_macro"].mean(),
                "f1_macro_std": scores["test_f1_macro"].std(),
            })
        # max conserva el primer candidato en un empate y las profundidades van de menor a mayor.
        mejor = max(filas, key=lambda fila: fila["f1_macro_cv"])
        mejores[nombre] = modelo.set_params(max_depth=mejor["profundidad"]).fit(X, y)
        resultados.extend(filas)
    return resultados, mejores


def guardar_csv(destino, filas):
    with destino.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=filas[0].keys())
        escritor.writeheader()
        escritor.writerows(filas)


def graficar_resultados(filas_cv, modelos, datos, salida):
    import matplotlib.pyplot as plt

    colores = {ARBOL: "#245888", BOSQUE: "#a74827"}
    posiciones = np.arange(len(PROFUNDIDADES))
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True, layout="constrained")
    for eje, campo, titulo in zip(ejes, ("accuracy", "f1_macro"), ("Exactitud", "F1 macro")):
        for nombre, modelo in modelos.items():
            filas = [fila for fila in filas_cv if fila["modelo"] == nombre]
            valores = [fila[f"{campo}_cv"] for fila in filas]
            errores = [fila[f"{campo}_std"] for fila in filas]
            mejor = PROFUNDIDADES.index(modelo.max_depth)
            eje.errorbar(posiciones, valores, yerr=errores, marker="o", capsize=3,
                         label=nombre, color=colores[nombre])
            eje.scatter(mejor, valores[mejor], s=145, facecolors="none", edgecolors=colores[nombre],
                        linewidths=1.4, zorder=5)
        eje.set(title=titulo, xlabel="Profundidad máxima",
                xticks=posiciones, xticklabels=["Libre" if p is None else str(p) for p in PROFUNDIDADES])
        eje.grid(axis="y", alpha=0.25)
    ejes[0].set_ylabel("Puntuación media ± desviación estándar")
    ejes[0].legend(loc="lower right")
    fig.suptitle("Validación cruzada estratificada · Wine", fontsize=15)
    fig.savefig(salida / "comparacion_profundidades.png", dpi=170)
    plt.close(fig)

    rasgos = np.asarray(datos.feature_names)
    indice = np.argsort(np.mean([modelo.feature_importances_ for modelo in modelos.values()], axis=0))
    fig, eje = plt.subplots(figsize=(8.6, 5.5), layout="constrained")
    posiciones = np.arange(len(rasgos))
    for desplazamiento, (nombre, modelo) in zip((-0.18, 0.18), modelos.items()):
        eje.barh(posiciones + desplazamiento, modelo.feature_importances_[indice], height=0.34,
                 label=nombre, color=colores[nombre])
    eje.set(title="Importancia de características por reducción de impureza", xlabel="Importancia",
            yticks=posiciones, yticklabels=rasgos[indice])
    eje.grid(axis="x", alpha=0.22)
    eje.legend(loc="lower right")
    fig.savefig(salida / "importancia_caracteristicas.png", dpi=170)
    plt.close(fig)

    arbol = modelos[ARBOL]
    fig, eje = plt.subplots(figsize=(max(12, 1.9 * arbol.get_n_leaves()), max(5, 1.5 * arbol.get_depth())),
                            layout="constrained")
    plot_tree(arbol, feature_names=datos.feature_names, class_names=list(datos.target_names),
              filled=True, rounded=True, proportion=False, impurity=False, precision=2, ax=eje,
              fontsize=9)
    eje.set_title(f"Árbol seleccionado · profundidad efectiva {arbol.get_depth()}", fontsize=15)
    fig.savefig(salida / "estructura_arbol.png", dpi=170)
    plt.close(fig)


def ejecutar_experimento(salida, semilla=42):
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    datos = load_wine()
    X_ent, X_prueba, y_ent, y_prueba = train_test_split(
        datos.data, datos.target, test_size=0.25, stratify=datos.target, random_state=semilla
    )
    filas_cv, modelos = evaluar_profundidades(X_ent, y_ent, semilla)
    filas_prueba = []
    for nombre, modelo in modelos.items():
        pred = modelo.predict(X_prueba)
        fila = {
            "modelo": nombre,
            "profundidad_elegida": modelo.max_depth if modelo.max_depth is not None else "Libre",
            "accuracy_prueba": accuracy_score(y_prueba, pred),
            "f1_macro_prueba": f1_score(y_prueba, pred, average="macro"),
        }
        filas_prueba.append(fila)
        print(f"{nombre} · profundidad={fila['profundidad_elegida']} · "
              f"accuracy={fila['accuracy_prueba']:.4f} · F1 macro={fila['f1_macro_prueba']:.4f}")

    guardar_csv(salida / "validacion_profundidades.csv", [
        {**fila, "profundidad": "Libre" if fila["profundidad"] is None else fila["profundidad"]}
        for fila in filas_cv
    ])
    guardar_csv(salida / "metricas_prueba.csv", filas_prueba)
    graficar_resultados(filas_cv, modelos, datos, salida)
    return filas_cv, filas_prueba


def main():
    import matplotlib

    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=Path(__file__).parent / "resultados" / "arboles")
    args = parser.parse_args()
    ejecutar_experimento(args.salida)


if __name__ == "__main__":
    main()
