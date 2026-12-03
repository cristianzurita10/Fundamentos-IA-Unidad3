from pathlib import Path

import pytest

from demostracion_fhcp import Grafo, leer_hcp, penalizacion, recocido


INSTANCIA = Path(__file__).resolve().parents[1] / "instancias_demo" / "ciclo12.hcp"


def test_penalizacion_incluye_el_cierre_y_rechaza_repeticiones():
    grafo = Grafo(3, frozenset({(1, 2), (2, 3)}))
    assert penalizacion(grafo, [1, 2, 3]) == 1
    with pytest.raises(ValueError, match="exactamente una vez"):
        penalizacion(grafo, [1, 2, 2])


def test_recocido_reproducible_encuentra_un_ciclo_en_el_ejemplo():
    grafo = leer_hcp(INSTANCIA)
    ruta, historial = recocido(grafo, semilla=42)
    assert grafo.orden == 12
    assert historial[0] > historial[-1] == penalizacion(grafo, ruta) == 0
    assert all(siguiente <= anterior for anterior, siguiente in zip(historial, historial[1:]))
    assert (ruta, historial) == recocido(grafo, semilla=42)
