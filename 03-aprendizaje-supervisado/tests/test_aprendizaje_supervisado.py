import numpy as np
import pytest
from sklearn.datasets import load_wine

from knn_manual import KNNManual
from perceptron_desde_cero import Perceptron, generar_datasets
from tree_clasificator import ARBOL, BOSQUE, PROFUNDIDADES, evaluar_profundidades


@pytest.mark.parametrize(("distancia", "p", "esperada"), [
    ("euclidiana", 3, 5), ("manhattan", 3, 7), ("minkowski", 3, 91 ** (1 / 3)),
])
def test_knn_distancias(distancia, p, esperada):
    modelo = KNNManual(k=1, distancia=distancia, p=p).fit([[3, 4], [0, 0]], [1, 0])
    assert modelo.distancias_a([0, 0]) == pytest.approx([esperada, 0])


def test_knn_predice_por_voto_y_desempata_por_cercania():
    X = [[0], [1], [2], [10]]
    y = ["azul", "rojo", "rojo", "verde"]
    assert KNNManual(3).fit(X, y).predict([[0.1]])[0] == "rojo"
    assert KNNManual(2).fit(X, y).predict([[0.1]])[0] == "azul"


def test_minkowski_con_p_grande_mantiene_distancias_finitas_y_el_vecino_correcto():
    modelo = KNNManual(1, distancia="minkowski", p=1000).fit([[10, 10], [5, 5], [0, 0]], [0, 1, 2])
    assert modelo.distancias_a([0, 0]) == pytest.approx([10 * 2 ** 0.001, 5 * 2 ** 0.001, 0])
    assert modelo.predict([[2, 2]])[0] == 2


def test_knn_valida_hiperparametros_y_muestras():
    with pytest.raises(ValueError, match="Minkowski"):
        KNNManual(distancia="minkowski", p=0.5)
    with pytest.raises(ValueError, match="al menos k"):
        KNNManual(k=2).fit([[0, 0]], [1])
    with pytest.raises(RuntimeError, match="fit"):
        KNNManual(k=1).predict([[0]])


def test_perceptron_aprende_un_separador_y_registra_el_estado():
    X, y = generar_datasets()["Linealmente separable"]
    modelo = Perceptron().fit(X, y)
    assert np.array_equal(modelo.predict(X), y)
    assert modelo.historial_[-1].errores == 0
    assert modelo.historial_[-1].pesos == pytest.approx(modelo.pesos_)
    assert modelo.historial_[-1].sesgo == pytest.approx(modelo.sesgo_)
    assert any(fila.actualizaciones for fila in modelo.historial_)


def test_perceptron_no_encuentra_un_separador_lineal_para_xor():
    X, y = generar_datasets()["XOR"]
    modelo = Perceptron(max_epocas=12).fit(X, y)
    assert len(modelo.historial_) == 12
    assert all(fila.errores > 0 for fila in modelo.historial_)
    assert modelo.historial_[-1].errores == np.count_nonzero(modelo.predict(X) != y)


def test_arboles_exploran_profundidades_y_eligen_por_f1():
    X, y = load_wine(return_X_y=True)
    filas, modelos = evaluar_profundidades(X, y)
    assert set(modelos) == {ARBOL, BOSQUE}
    for nombre, modelo in modelos.items():
        evaluaciones = [fila for fila in filas if fila["modelo"] == nombre]
        assert tuple(fila["profundidad"] for fila in evaluaciones) == PROFUNDIDADES
        mejor = max(evaluaciones, key=lambda fila: fila["f1_macro_cv"])
        assert modelo.max_depth == mejor["profundidad"]
        assert modelo.feature_importances_.shape == (X.shape[1],)
        assert modelo.feature_importances_.sum() == pytest.approx(1)
        assert 0 <= mejor["accuracy_cv"] <= 1
