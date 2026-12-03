"""Versión ejecutable derivada del cuaderno Proyecto_KNN_Colab.ipynb."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_moons
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def ejecutar(salida):
    import matplotlib.pyplot as plt

    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    semilla = 42
    niveles_ruido = (0.10, 0.35)

    datos = {
        ruido: make_moons(n_samples=600, noise=ruido, random_state=semilla)
        for ruido in niveles_ruido
    }

    valores_k = list(range(1, 32, 2))
    validacion = StratifiedKFold(n_splits=5, shuffle=True, random_state=semilla)
    experimentos = {}
    filas = []

    for ruido, (X, y) in datos.items():
        X_ent, X_prueba, y_ent, y_prueba = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=semilla
        )

        modelo = make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(metric="euclidean", weights="uniform"),
        )
        busqueda = GridSearchCV(
            modelo,
            param_grid={"kneighborsclassifier__n_neighbors": valores_k},
            cv=validacion,
            scoring="accuracy",
        )
        busqueda.fit(X_ent, y_ent)

        predicciones = busqueda.predict(X_prueba)
        experimentos[ruido] = (busqueda, X_ent, y_ent, y_prueba, predicciones)
        filas.append({
            "Ruido": ruido,
            "Mejor k": busqueda.best_params_["kneighborsclassifier__n_neighbors"],
            "Exactitud en validación": busqueda.best_score_,
            "Exactitud en prueba": accuracy_score(y_prueba, predicciones),
            "Aciertos": f"{np.count_nonzero(y_prueba == predicciones)}/{len(y_prueba)}",
        })

    resumen = pd.DataFrame(filas).set_index("Ruido")
    print(resumen.to_string(formatters={
        "Exactitud en validación": "{:.2%}".format,
        "Exactitud en prueba": "{:.2%}".format,
    }))
    resumen.to_csv(salida / "resultados_knn.csv", encoding="utf-8")

    cantidad_paneles = len(experimentos) + 1
    fig, ejes = plt.subplots(
        1, cantidad_paneles, figsize=(4.3 * cantidad_paneles, 4), layout="constrained"
    )
    for eje, (ruido, (busqueda, _, _, y_prueba, predicciones)) in zip(ejes[1:], experimentos.items()):
        resultados = busqueda.cv_results_
        promedio = resultados["mean_test_score"]
        (linea,) = ejes[0].plot(valores_k, promedio, "o-", markersize=4, label=f"Ruido {ruido:.2f}")
        mejor_k = busqueda.best_params_["kneighborsclassifier__n_neighbors"]
        ejes[0].scatter(mejor_k, busqueda.best_score_, s=95, facecolors="none", edgecolors=linea.get_color())

        ConfusionMatrixDisplay.from_predictions(
            y_prueba, predicciones, labels=[0, 1], cmap="Blues", colorbar=False, ax=eje
        )
        eje.set(title=f"Prueba · ruido {ruido:.2f}", xlabel="Clase predicha", ylabel="Clase real")

    ejes[0].set(title="Exactitud según k", xlabel="Número de vecinos (k)", ylabel="Exactitud promedio")
    ejes[0].grid(alpha=0.25)
    ejes[0].set_xticks(valores_k[::2])
    ejes[0].legend()
    fig.savefig(salida / "experimentos_knn.png", dpi=170)
    plt.close(fig)

    fig, ejes = plt.subplots(1, len(experimentos), figsize=(8.5, 4), layout="constrained")
    for eje, (ruido, (_, _, _, y_prueba, predicciones)) in zip(ejes, experimentos.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_prueba, predicciones, labels=[0, 1], cmap="Blues", colorbar=False, ax=eje
        )
        eje.set(title=f"Prueba · ruido {ruido:.2f}", xlabel="Clase predicha", ylabel="Clase real")
    fig.savefig(salida / "matriz_confusion_knn.png", dpi=170)
    plt.close(fig)

    ruido_alto = niveles_ruido[-1]
    _, _, _, y_prueba, predicciones = experimentos[ruido_alto]
    print(f"Reporte por clase con ruido {ruido_alto:.2f}")
    print(classification_report(y_prueba, predicciones, digits=3, zero_division=0))

    busqueda, X_ent, y_ent, _, _ = experimentos[ruido_alto]
    modelo_final = busqueda.best_estimator_
    punto_nuevo = np.array([[0.50, 0.35]])
    clase_predicha = modelo_final.predict(punto_nuevo)[0]

    escalador = modelo_final.named_steps["standardscaler"]
    knn = modelo_final.named_steps["kneighborsclassifier"]
    distancias, indices = knn.kneighbors(escalador.transform(punto_nuevo))
    vecinos = indices[0]
    clases_vecinas = y_ent[vecinos]
    votos = np.bincount(clases_vecinas, minlength=2)

    tabla_vecinos = pd.DataFrame({
        "x1": X_ent[vecinos, 0],
        "x2": X_ent[vecinos, 1],
        "Clase": clases_vecinas,
        "Distancia estandarizada": distancias[0],
    }, index=np.arange(1, len(vecinos) + 1))
    tabla_vecinos.index.name = "Vecino"
    print(tabla_vecinos.round(3).to_string())
    print(f"\nVotos para clase 0 = {votos[0]} | Votos para clase 1 = {votos[1]}")
    x1, x2 = punto_nuevo[0]
    print(f"Clase predicha para ({x1:.2f}, {x2:.2f}) = {clase_predicha}")

def main():
    import matplotlib

    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=Path(__file__).parent / "resultados" / "colab_recuperado")
    args = parser.parse_args()
    ejecutar(args.salida)


if __name__ == "__main__":
    main()
