"""Pruebas automáticas: lógica del modelo, base de datos y flujo completo de la interfaz."""
import sqlite3
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import db
from src.model import cargar_dataset, entrenar, evaluar, predecir, similares
from tests import casos_prueba

RAIZ_DB = db.RUTA_DB
APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def bd_limpia():
    st.cache_resource.clear()  # la conexión cacheada apuntaría a un archivo ya borrado
    RAIZ_DB.unlink(missing_ok=True)
    yield
    st.cache_resource.clear()
    RAIZ_DB.unlink(missing_ok=True)


def _boton(at, etiqueta):
    return [b for b in at.button if b.label == etiqueta][0]


def test_metricas_minimas():
    ev = evaluar(cargar_dataset())
    assert ev.accuracy >= 0.70
    assert ev.reporte.loc["promedio macro", "f1"] >= 0.70
    assert ev.matriz.values.sum() == 100


def test_prediccion_y_recomendacion():
    df = cargar_dataset()
    pipe = entrenar(df)
    r = predecir(pipe, "El firewall bloquea el acceso a la plataforma", 0.7)
    assert r["categoria"] == "Soporte Técnico"
    assert abs(sum(r["probabilidades"].values()) - 1) < 1e-9
    s = similares(pipe, df, "El firewall bloquea el acceso a la plataforma", 3)
    assert len(s) == 3 and s["similitud"].is_monotonic_decreasing


def test_casos_de_prueba_documentados():
    assert all(f["cumple"] for f in casos_prueba.ejecutar())


def test_bd_flujo_validacion():
    con = db.conectar(RAIZ_DB)
    db.inicializar(con, cargar_dataset())
    rid = db.archivar(con, "texto de prueba", "Finanzas", 0.5, automatico=False)
    assert db.reportes(con, "pendiente")["id"].tolist() == [rid]
    assert db.validar(con, rid, "Soporte Técnico") is True        # corrección
    assert db.reportes(con, "pendiente").empty
    assert len(db.correcciones(con)) == 1
    assert db.reportes(con).set_index("id").loc[rid, "categoria"] == "Soporte Técnico"  # prevalece la persona
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO reportes VALUES ('X','t','c',NULL,'otro','nuevo','hoy')")


def test_ui_texto_corto_muestra_error():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_area[0].set_value("servidor").run()
    _boton(at, "Clasificar y archivar").click().run()
    assert any("demasiado corto" in e.value for e in at.error)
    assert not at.exception


def test_ui_flujo_completo_track_a_b_correccion_y_reentrenamiento():
    at = AppTest.from_file(APP, default_timeout=90).run()
    # Track A
    at.text_area[0].set_value("El servidor de correo no envía mensajes y varios usuarios no pueden iniciar sesión en la red.").run()
    _boton(at, "Clasificar y archivar").click().run()
    assert any("archivó automáticamente" in s.value for s in at.success)
    # Track B
    at.text_area[0].set_value("Se solicita revisar el costo y la instalación de las licencias para el personal nuevo.").run()
    _boton(at, "Clasificar y archivar").click().run()
    assert any("pendiente" in w.value for w in at.warning)
    # corrección humana de la categoría
    at.selectbox(key="final_ultimo").set_value("Finanzas").run()
    _boton(at, "Confirmar categoría").click().run()
    con = db.conectar(RAIZ_DB)
    assert len(db.correcciones(con)) == 1
    assert db.reportes(con, "pendiente").empty
    # reentrenamiento con el reporte validado
    _boton(at, "Reentrenar con histórico + reportes validados").click().run()
    assert any("reentrenado con 101" in s.value for s in at.success)
    assert not at.exception
