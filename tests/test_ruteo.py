"""Reglas Ruta A / Ruta B: una prueba por condición, sobre la función pura decidir_ruta."""
from dataclasses import replace

import pytest

from src.model import CONFIG_DEFECTO, ConfigRuteo, decidir_ruta, predecir

CFG = ConfigRuteo(umbral=0.70, margen_minimo=0.20, min_tokens=8, min_tokens_conocidos=5,
                  min_cobertura_vocab=0.50, max_prob_unknown=0.20)
# Caso base que pasa todas las condiciones
OK = dict(top1="PEDIMENTO", p1=0.90, p2=0.05, p_unknown=0.03, n_tokens=40, n_conocidos=35, cobertura=0.85)


def _ruta(**cambios):
    return decidir_ruta(**{**OK, **cambios}, cfg=CFG)


def test_todas_las_condiciones_pasan_ruta_a():
    assert _ruta() == []


def test_probabilidad_baja():
    assert _ruta(p1=0.65, p2=0.05) == ["PROBABILIDAD_BAJA"]


def test_margen_bajo():
    assert _ruta(p1=0.75, p2=0.60, p_unknown=0.0) == ["MARGEN_BAJO"]


@pytest.mark.parametrize("conocidos,cobertura", [(3, 0.9), (30, 0.40)])
def test_sin_vocabulario_conocido(conocidos, cobertura):
    assert _ruta(n_conocidos=conocidos, cobertura=cobertura) == ["SIN_VOCABULARIO_CONOCIDO"]


def test_demasiado_corto():
    assert _ruta(n_tokens=4, n_conocidos=4, cobertura=1.0) == ["TEXTO_DEMASIADO_CORTO", "SIN_VOCABULARIO_CONOCIDO"]
    assert "TEXTO_DEMASIADO_CORTO" in _ruta(n_tokens=7, n_conocidos=7, cobertura=1.0)


def test_texto_vacio():
    assert "TEXTO_VACIO" in _ruta(n_tokens=0, n_conocidos=0, cobertura=0.0)


def test_regla_fuera_de_dominio():
    assert _ruta(p_unknown=0.25, p1=0.72, p2=0.25) == ["SENAL_FUERA_DE_DOMINIO"]


def test_unknown_predicho_nunca_va_a_ruta_a():
    assert _ruta(top1="UNKNOWN_OR_OUT_OF_DOMAIN", p1=0.99, p2=0.01, p_unknown=0.99) == ["CLASE_UNKNOWN_PREDICHA"]


def test_se_listan_todos_los_motivos():
    m = _ruta(top1="UNKNOWN_OR_OUT_OF_DOMAIN", p1=0.40, p2=0.35, n_tokens=3, n_conocidos=0, cobertura=0.0)
    assert m == ["TEXTO_DEMASIADO_CORTO", "SIN_VOCABULARIO_CONOCIDO", "PROBABILIDAD_BAJA", "MARGEN_BAJO",
                 "CLASE_UNKNOWN_PREDICHA"]


def test_version_de_umbral_derivada_del_contenido():
    assert CONFIG_DEFECTO.version == ConfigRuteo().version
    assert replace(CONFIG_DEFECTO, umbral=0.5).version != CONFIG_DEFECTO.version


def test_predecir_devuelve_campos_de_auditoria(pipe, df):
    r = predecir(pipe, df["extracted_text"].iloc[0])
    for k in ("DocumentTypePredicted", "ProbabilityTop1", "ProbabilityTop2", "ProbabilityMargin", "ThresholdUsed",
              "Route", "RouteReasons", "ThresholdVersion"):
        assert k in r
    assert r["ProbabilityTop1"] >= r["ProbabilityTop2"]
    assert abs(sum(r["probabilidades"].values()) - 1) < 1e-9
    assert r["Route"] == ("A" if not r["RouteReasons"] else "B")


def test_predecir_texto_vacio_va_a_ruta_b(pipe):
    r = predecir(pipe, "")
    assert r["Route"] == "B" and "TEXTO_VACIO" in r["RouteReasons"]
