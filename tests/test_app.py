"""Flujo de la interfaz con AppTest (sin navegador). Usa base de datos y carpeta de modelos temporales."""
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import db
from tests.casos_prueba import AMBIGUO

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def at(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOKNOWLEDGE_DB", str(tmp_path / "t.db"))
    monkeypatch.setenv("AUTOKNOWLEDGE_MODELOS", str(tmp_path / "models"))
    st.cache_resource.clear()
    st.cache_data.clear()
    app = AppTest.from_file(APP, default_timeout=120).run()
    yield app
    st.cache_resource.clear()


def _boton(at, etiqueta):
    return [b for b in at.button if b.label == etiqueta][0]


def test_banner_sintetico_visible_y_sin_categorias_de_oficina(at):
    assert not at.exception
    textos = [w.value for w in at.warning]
    assert any("Dataset sintético, métricas no representan desempeño en producción." in t for t in textos)
    todo = " ".join(str(e.value) for e in at.main.children.values() if hasattr(e, "value"))
    for viejo in ("Recursos Humanos", "Soporte Técnico", "Finanzas"):
        assert viejo not in todo


def test_texto_vacio_muestra_error(at):
    _boton(at, "Clasificar").click().run()
    assert any("No hay texto" in e.value for e in at.error)


def test_ruta_b_muestra_motivos_y_revision_queda_registrada(at, tmp_path):
    at.sidebar.text_input(key="revisor").set_value("ana").run()
    at.text_area[0].set_value(AMBIGUO).run()
    _boton(at, "Clasificar").click().run()
    assert not at.exception
    etiquetas = {m.label for m in at.metric}
    assert {"Top-1", "Top-2", "Margen", "Ruta"} <= etiquetas
    assert any("pendiente de revisión" in w.value for w in at.warning)
    assert any("PROBABILIDAD_BAJA" in m.value for m in at.markdown)
    at.radio(key="acc_ultimo").set_value(f"Marcar UNKNOWN_OR_OUT_OF_DOMAIN").run()
    at.selectbox(key="mot_ultimo").set_value("FUERA_DE_CATALOGO").run()
    [b for b in at.button if b.label == "Guardar decisión"][0].click().run()
    assert not at.exception
    con = db.conectar(tmp_path / "t.db")
    rev = db.revisiones(con)
    assert len(rev) == 1 and rev["Reviewer"].iloc[0] == "ana" and rev["ApprovedForRetraining"].iloc[0] == 0
    assert db.predicciones(con, "PENDIENTE").empty
    assert (tmp_path / "models" / "ACTIVO.json").exists()  # el modelo activo persiste en disco
