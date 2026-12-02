"""Escenarios obligatorios del roadmap. Los textos y resultados esperados están en tests/casos_prueba.py."""
import pytest

from src.datos_aduanas import cargar_dataset_aduanas
from src.model import similares, terminos_clave
from tests import casos_prueba

FILAS = casos_prueba.ejecutar()


@pytest.mark.parametrize("fila", FILAS, ids=[f["caso"] for f in FILAS])
def test_escenario(fila):
    assert fila["cumple"], f"Esperado: {fila['esperado']}; obtenido: {fila['top1']} ruta {fila['ruta']} {fila['motivos']}"


@pytest.mark.xfail(strict=True, reason=(
    "Limitación conocida (docs/metricas_aduanas.md §4): con 2 familias de entrenamiento por clase, las familias "
    "bilingües WAYBILL_MINIMAL_BI y CARTA_PORTE_INTL_BI se confunden entre sí con probabilidad >= 0.80 y llegan a "
    "Ruta A. Si esta prueba empieza a pasar, quitar el xfail."))
def test_plantilla_nueva_no_llega_a_ruta_a_con_clase_equivocada():
    loto = casos_prueba.plantilla_nueva()
    assert int(loto["ruta_a_erronea"].sum()) == 0


def test_similares_y_terminos_clave_funcionan_con_documentos_aduaneros(pipe):
    df = cargar_dataset_aduanas()
    texto = casos_prueba.TIPICOS["PACKING_LIST"]
    s = similares(pipe, df, texto, 3)
    assert len(s) == 3 and s["similitud"].is_monotonic_decreasing
    assert s.iloc[0]["final_category"] == "PACKING_LIST"
    assert terminos_clave(pipe, texto, 5)
