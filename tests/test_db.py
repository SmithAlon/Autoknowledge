"""Migración SQLite idempotente, campos de auditoría y revisiones."""
import sqlite3

import pytest

from src import db
from src.datos_aduanas import cargar_catalogo
from src.model import predecir

VERSIONES = {"ModelVersion": "modelo-x", "VectorizerVersion": "tfidf-x", "DatasetVersion": "customs_v1-x",
             "LabelCatalogVersion": "catalogo-x", "PreprocessingVersion": "prep-x"}
CLASES = cargar_catalogo().activas

ESQUEMA_PROTOTIPO = """
CREATE TABLE reportes (id TEXT PRIMARY KEY, texto TEXT NOT NULL, categoria TEXT NOT NULL, confianza REAL,
    estado TEXT NOT NULL CHECK (estado IN ('validado','automatico','pendiente')),
    origen TEXT NOT NULL CHECK (origen IN ('historico','nuevo')), fecha TEXT NOT NULL);
CREATE TABLE correcciones (id INTEGER PRIMARY KEY AUTOINCREMENT, reporte_id TEXT NOT NULL REFERENCES reportes(id),
    categoria_predicha TEXT NOT NULL, categoria_final TEXT NOT NULL, confianza REAL, fecha TEXT NOT NULL);
INSERT INTO reportes VALUES ('REP-001','texto viejo','Finanzas',0.8,'validado','historico','2025-01-01');
INSERT INTO correcciones (reporte_id, categoria_predicha, categoria_final, confianza, fecha)
    VALUES ('REP-001','Finanzas','Recursos Humanos',0.5,'2025-01-02');
"""


@pytest.fixture
def con(tmp_path):
    c = db.conectar(tmp_path / "t.db")
    yield c
    c.close()


def _prediccion(pipe, con, texto="PACKING LIST pallet net weight gross weight cartons shipment dimensions lot"):
    r = predecir(pipe, texto)
    return db.registrar_prediccion(con, texto, r, VERSIONES, "doc.txt"), r


def test_migracion_desde_base_del_prototipo_conserva_datos_y_es_idempotente(tmp_path):
    ruta = tmp_path / "vieja.db"
    with sqlite3.connect(ruta) as c:
        c.executescript(ESQUEMA_PROTOTIPO)
    for _ in range(3):  # conectar varias veces = migrar varias veces
        con = db.conectar(ruta)
        assert con.execute("PRAGMA user_version").fetchone()[0] == db.VERSION_ESQUEMA
        con.close()
    con = db.conectar(ruta)
    assert con.execute("SELECT texto FROM reportes").fetchall()[0][0] == "texto viejo"
    assert con.execute("SELECT COUNT(*) FROM correcciones").fetchone()[0] == 1
    tablas = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"reportes", "correcciones", "predicciones", "revisiones"} <= tablas


def test_migrar_dos_veces_no_cambia_nada(con):
    antes = con.execute("SELECT sql FROM sqlite_master ORDER BY name").fetchall()
    assert db.migrar(con) == db.migrar(con) == db.VERSION_ESQUEMA
    assert con.execute("SELECT sql FROM sqlite_master ORDER BY name").fetchall() == antes


def test_prediccion_guarda_todos_los_campos_de_auditoria(con, pipe):
    did, r = _prediccion(pipe, con)
    fila = db.predicciones(con).set_index("DocumentID").loc[did]
    cols = set(db.predicciones(con).columns)
    assert set(db.CAMPOS_AUDITORIA) <= cols
    for k in ("ModelVersion", "VectorizerVersion", "DatasetVersion", "LabelCatalogVersion", "PreprocessingVersion",
              "ThresholdVersion", "PredictedAt", "OriginalFileName", "DocumentTypePredicted"):
        assert fila[k], k
    assert fila["ThresholdVersion"] == r["ThresholdVersion"]
    assert fila["ValidationStatus"] == ("AUTOMATICO" if r["Route"] == "A" else "PENDIENTE")
    assert list(fila["RouteReasons"]) == r["RouteReasons"]


def test_prediccion_sin_versiones_se_rechaza(con, pipe):
    r = predecir(pipe, "texto")
    with pytest.raises(ValueError, match="Faltan versiones"):
        db.registrar_prediccion(con, "texto", r, {**VERSIONES, "ModelVersion": ""})


def test_revision_registra_auditoria_y_aprobacion_por_defecto_falsa(con, pipe):
    did, r = _prediccion(pipe, con)
    otra = next(c for c in CLASES if c != r["DocumentTypePredicted"])
    rid = db.revisar(con, did, "ana", "CORREGIR", otra, "CLASE_INCORRECTA", CLASES, "título engañoso")
    rev = db.revisiones(con).set_index("id").loc[rid]
    assert rev["Reviewer"] == "ana" and rev["OriginalPrediction"] == r["DocumentTypePredicted"]
    assert rev["OriginalProbability"] == pytest.approx(r["ProbabilityTop1"])
    assert rev["FinalDecision"] == otra and rev["ReasonCode"] == "CLASE_INCORRECTA"
    assert rev["ModelVersion"] == "modelo-x" and rev["Notes"] == "título engañoso"
    assert rev["ApprovedForRetraining"] == 0
    p = db.predicciones(con).set_index("DocumentID").loc[did]
    assert p["FinalValidatedCategory"] == otra and p["ValidationStatus"] == "CORREGIDO" and p["ValidatedBy"] == "ana"
    assert db.correcciones_aprobadas(con).empty


def test_acciones_unknown_y_nueva_categoria(con, pipe):
    d1, _ = _prediccion(pipe, con)
    d2, _ = _prediccion(pipe, con)
    db.revisar(con, d1, "ana", "ASIGNAR_UNKNOWN", None, "FUERA_DE_CATALOGO", CLASES)
    db.revisar(con, d2, "ana", "CANDIDATO_NUEVA_CATEGORIA", None, "CATEGORIA_NUEVA", CLASES,
               categoria_candidata="WAREHOUSE_RECEIPT")
    p = db.predicciones(con).set_index("DocumentID")
    assert p.loc[d1, "FinalValidatedCategory"] == p.loc[d2, "FinalValidatedCategory"] == "UNKNOWN_OR_OUT_OF_DOMAIN"
    assert p.loc[d2, "ValidationStatus"] == "CANDIDATO_NUEVA_CATEGORIA"
    assert db.revisiones(con)["NewCategoryCandidate"].dropna().tolist() == ["WAREHOUSE_RECEIPT"]


@pytest.mark.parametrize("kw,mensaje", [
    (dict(revisor=""), "quién revisa"),
    (dict(accion="CORREGIR", categoria_final="INVENTORY_REPORT"), "no es una categoría aprobada"),
    (dict(accion="CANDIDATO_NUEVA_CATEGORIA", motivo="CATEGORIA_NUEVA"), "nombre propuesto"),
    (dict(motivo="OTRO"), "requiere una nota"),
])
def test_revision_invalida_se_rechaza(con, pipe, kw, mensaje):
    did, _ = _prediccion(pipe, con)
    args = dict(revisor="ana", accion="CONFIRMAR", categoria_final=None, motivo="CONFIRMA_MODELO") | kw
    with pytest.raises(db.ErrorRevision, match=mensaje):
        db.revisar(con, did, args["revisor"], args["accion"], args["categoria_final"], args["motivo"], CLASES)


def test_solo_se_aprueba_la_ultima_revision(con, pipe):
    did, r = _prediccion(pipe, con)
    r1 = db.revisar(con, did, "ana", "CONFIRMAR", None, "CONFIRMA_MODELO", CLASES)
    r2 = db.revisar(con, did, "luis", "ASIGNAR_UNKNOWN", None, "FUERA_DE_CATALOGO", CLASES)
    with pytest.raises(db.ErrorRevision, match="más reciente"):
        db.aprobar_para_reentrenamiento(con, r1, "jefa")
    db.aprobar_para_reentrenamiento(con, r2, "jefa")
    ap = db.correcciones_aprobadas(con)
    assert ap["final_category"].tolist() == ["UNKNOWN_OR_OUT_OF_DOMAIN"]
