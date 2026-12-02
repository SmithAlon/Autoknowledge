"""Evaluación agrupada: la verificación de fuga debe dispararse si un grupo se parte."""
import numpy as np
import pytest
from sklearn.model_selection import KFold

from src import evaluacion_aduanas as ev


def test_asegurar_sin_fuga_detecta_grupo_compartido():
    with pytest.raises(ev.FugaDePlantilla, match="G2"):
        ev.asegurar_sin_fuga(["G1", "G2"], ["G2", "G3"])
    ev.asegurar_sin_fuga(["G1"], ["G2"])  # sin fuga no falla


def test_fuga_se_dispara_si_el_divisor_ignora_los_grupos(df, monkeypatch):
    """Si alguien cambia el divisor por uno que no respeta grupos, la evaluación debe fallar, no seguir."""
    class DivisorSinGrupos:
        def __init__(self, n_splits, shuffle, random_state):
            self.kf = KFold(n_splits, shuffle=True, random_state=random_state)

        def split(self, X, y, groups):
            return self.kf.split(X)

    monkeypatch.setattr(ev, "StratifiedGroupKFold", DivisorSinGrupos)
    with pytest.raises(ev.FugaDePlantilla):
        ev.predicciones_agrupadas(df)


def test_predicciones_agrupadas_cubren_todo_sin_fuga(df):
    oof = ev.predicciones_agrupadas(df, semilla=42)
    assert len(oof) == len(df) and oof["record_id"].is_unique
    # cada grupo cae completo en un solo pliegue
    assert (oof.groupby("grupo")["pliegue"].nunique() == 1).all()
    assert np.allclose(oof["margen"], oof["p1"] - oof["p2"])


def test_recomendar_elige_cero_fp_y_mayor_cobertura():
    import pandas as pd
    t = pd.DataFrame([
        {"umbral": 0.5, "margen": 0.0, "max_p_unknown": 0.2, "cobertura_a_media": 0.6, "fp_criticos_total": 3},
        {"umbral": 0.7, "margen": 0.0, "max_p_unknown": 0.2, "cobertura_a_media": 0.3, "fp_criticos_total": 0},
        {"umbral": 0.8, "margen": 0.0, "max_p_unknown": 0.2, "cobertura_a_media": 0.1, "fp_criticos_total": 0},
    ])
    rec = ev.recomendar(t)
    assert rec["umbral"] == 0.7 and rec["criterio"].startswith("0 FP")


def test_quitar_marcas_sinteticas():
    t = "SYNTHETIC - NOT VALID FOR COMMERCIAL, TAX, TRANSPORT, OR CUSTOMS USE\nCOMMERCIAL INVOICE TEST-TRAILER-4"
    limpio = ev.quitar_marcas_sinteticas(t)
    assert "SYNTHETIC" not in limpio and "CUSTOMS" not in limpio and "COMMERCIAL INVOICE" in limpio
