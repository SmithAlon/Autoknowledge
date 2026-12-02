"""Repositorio SQLite: predicciones con campos de auditoría y bitácora de revisiones humanas.

Migraciones con PRAGMA user_version, idempotentes y sin borrar datos:
  v1 = esquema del prototipo de oficina (tablas `reportes` y `correcciones`; se conservan tal cual,
       la app aduanera ya no las usa, pero sus datos no se tocan).
  v2 = tablas aduaneras `predicciones` y `revisiones`.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .datos_aduanas import CLASE_UNKNOWN

RAIZ = Path(__file__).resolve().parent.parent
RUTA_DB = RAIZ / "data" / "autoknowledge.db"

MIGRACIONES = {
    1: """
CREATE TABLE IF NOT EXISTS reportes (
    id TEXT PRIMARY KEY,
    texto TEXT NOT NULL,
    categoria TEXT NOT NULL,
    confianza REAL,
    estado TEXT NOT NULL CHECK (estado IN ('validado','automatico','pendiente')),
    origen TEXT NOT NULL CHECK (origen IN ('historico','nuevo')),
    fecha TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS correcciones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reporte_id TEXT NOT NULL REFERENCES reportes(id),
    categoria_predicha TEXT NOT NULL,
    categoria_final TEXT NOT NULL,
    confianza REAL,
    fecha TEXT NOT NULL
);
""",
    2: """
CREATE TABLE IF NOT EXISTS predicciones (
    DocumentID TEXT PRIMARY KEY,
    OriginalFileName TEXT,
    ExtractedText TEXT NOT NULL,
    TextHash TEXT NOT NULL,
    DocumentTypePredicted TEXT NOT NULL,
    Top2Class TEXT,
    ProbabilityTop1 REAL NOT NULL,
    ProbabilityTop2 REAL NOT NULL,
    ProbabilityMargin REAL NOT NULL,
    ThresholdUsed REAL NOT NULL,
    MarginUsed REAL,
    Route TEXT NOT NULL CHECK (Route IN ('A','B')),
    RouteReasons TEXT NOT NULL,
    FinalValidatedCategory TEXT,
    ValidationStatus TEXT NOT NULL CHECK (ValidationStatus IN
        ('AUTOMATICO','PENDIENTE','CONFIRMADO','CORREGIDO','UNKNOWN_ASIGNADO','CANDIDATO_NUEVA_CATEGORIA')),
    ModelVersion TEXT NOT NULL,
    VectorizerVersion TEXT NOT NULL,
    DatasetVersion TEXT NOT NULL,
    LabelCatalogVersion TEXT NOT NULL,
    PreprocessingVersion TEXT NOT NULL,
    ThresholdVersion TEXT NOT NULL,
    PredictedAt TEXT NOT NULL,
    ValidatedAt TEXT,
    ValidatedBy TEXT
);
CREATE TABLE IF NOT EXISTS revisiones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    DocumentID TEXT NOT NULL REFERENCES predicciones(DocumentID),
    Reviewer TEXT NOT NULL,
    ReviewedAt TEXT NOT NULL,
    Action TEXT NOT NULL CHECK (Action IN ('CONFIRMAR','CORREGIR','ASIGNAR_UNKNOWN','CANDIDATO_NUEVA_CATEGORIA')),
    OriginalPrediction TEXT NOT NULL,
    OriginalProbability REAL NOT NULL,
    FinalDecision TEXT NOT NULL,
    ReasonCode TEXT NOT NULL,
    Notes TEXT,
    NewCategoryCandidate TEXT,
    ModelVersion TEXT NOT NULL,
    ApprovedForRetraining INTEGER NOT NULL DEFAULT 0 CHECK (ApprovedForRetraining IN (0,1)),
    ApprovedBy TEXT,
    ApprovedAt TEXT
);
CREATE INDEX IF NOT EXISTS ix_pred_estado ON predicciones(ValidationStatus);
CREATE INDEX IF NOT EXISTS ix_rev_doc ON revisiones(DocumentID);
""",
}
VERSION_ESQUEMA = max(MIGRACIONES)

CAMPOS_AUDITORIA = ["DocumentID", "OriginalFileName", "DocumentTypePredicted", "ProbabilityTop1", "ProbabilityTop2",
                    "ProbabilityMargin", "ThresholdUsed", "Route", "FinalValidatedCategory", "ValidationStatus",
                    "ModelVersion", "VectorizerVersion", "DatasetVersion", "LabelCatalogVersion",
                    "PreprocessingVersion", "ThresholdVersion", "PredictedAt", "ValidatedAt", "ValidatedBy"]
VERSIONES_REQUERIDAS = ["ModelVersion", "VectorizerVersion", "DatasetVersion", "LabelCatalogVersion",
                        "PreprocessingVersion", "ThresholdVersion"]

ACCIONES = {  # acción del revisor -> estado de validación resultante
    "CONFIRMAR": "CONFIRMADO", "CORREGIR": "CORREGIDO",
    "ASIGNAR_UNKNOWN": "UNKNOWN_ASIGNADO", "CANDIDATO_NUEVA_CATEGORIA": "CANDIDATO_NUEVA_CATEGORIA",
}
MOTIVOS_REVISION = {
    "CONFIRMA_MODELO": "La sugerencia del modelo es correcta",
    "CLASE_INCORRECTA": "El modelo eligió otra clase del catálogo",
    "FUERA_DE_CATALOGO": "El documento no pertenece al catálogo",
    "DOCUMENTO_MIXTO": "Mezcla varios tipos de documento",
    "TEXTO_ILEGIBLE": "Texto dañado o extracción incompleta",
    "CATEGORIA_NUEVA": "Parece una categoría que el catálogo aún no tiene",
    "OTRO": "Otro (explicar en notas)",
}


class ErrorRevision(ValueError):
    pass


def _ahora() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def migrar(con: sqlite3.Connection) -> int:
    """Aplica solo las migraciones pendientes. Llamarla varias veces no cambia nada."""
    actual = con.execute("PRAGMA user_version").fetchone()[0]
    for v in sorted(MIGRACIONES):
        if v > actual:
            with con:  # transacción: o se aplica completa o no se aplica
                con.executescript(MIGRACIONES[v])
                con.execute(f"PRAGMA user_version = {v}")
    return con.execute("PRAGMA user_version").fetchone()[0]


def conectar(ruta: Path = RUTA_DB) -> sqlite3.Connection:
    con = sqlite3.connect(ruta, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    migrar(con)
    return con


def siguiente_id(con) -> str:
    n = con.execute("SELECT COALESCE(MAX(CAST(SUBSTR(DocumentID, 5) AS INTEGER)), 0) FROM predicciones").fetchone()[0]
    return f"DOC-{n + 1:06d}"


def registrar_prediccion(con, texto: str, res: dict, versiones: dict, nombre_archivo: str | None = None) -> str:
    """Guarda la predicción con todas las versiones. Ruta A -> AUTOMATICO; Ruta B -> PENDIENTE."""
    faltan = [k for k in VERSIONES_REQUERIDAS if not versiones.get(k) and k != "ThresholdVersion"]
    if faltan:
        raise ValueError(f"Faltan versiones para auditar la predicción: {faltan}")
    with con:
        did = siguiente_id(con)
        con.execute(
            """INSERT INTO predicciones (DocumentID, OriginalFileName, ExtractedText, TextHash, DocumentTypePredicted,
               Top2Class, ProbabilityTop1, ProbabilityTop2, ProbabilityMargin, ThresholdUsed, MarginUsed, Route,
               RouteReasons, ValidationStatus, ModelVersion, VectorizerVersion, DatasetVersion, LabelCatalogVersion,
               PreprocessingVersion, ThresholdVersion, PredictedAt) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (did, nombre_archivo, texto, hashlib.sha256(texto.encode("utf-8")).hexdigest(),
             res["DocumentTypePredicted"], res["Top2Class"], res["ProbabilityTop1"], res["ProbabilityTop2"],
             res["ProbabilityMargin"], res["ThresholdUsed"], res.get("MarginUsed"), res["Route"],
             json.dumps(res["RouteReasons"]), "AUTOMATICO" if res["Route"] == "A" else "PENDIENTE",
             versiones["ModelVersion"], versiones["VectorizerVersion"], versiones["DatasetVersion"],
             versiones["LabelCatalogVersion"], versiones["PreprocessingVersion"], res["ThresholdVersion"], _ahora()))
    return did


def revisar(con, document_id: str, revisor: str, accion: str, categoria_final: str | None, motivo: str,
            clases_validas: list[str], notas: str = "", categoria_candidata: str | None = None) -> int:
    """Registra una decisión humana (prevalece sobre el modelo). Devuelve el id de la revisión."""
    revisor = (revisor or "").strip()
    if not revisor:
        raise ErrorRevision("Indica quién revisa.")
    if accion not in ACCIONES:
        raise ErrorRevision(f"Acción no válida: {accion}")
    if motivo not in MOTIVOS_REVISION:
        raise ErrorRevision(f"Motivo no válido: {motivo}")
    fila = con.execute("SELECT * FROM predicciones WHERE DocumentID=?", (document_id,)).fetchone()
    if fila is None:
        raise ErrorRevision(f"No existe {document_id}")
    if accion == "CONFIRMAR":
        categoria_final = fila["DocumentTypePredicted"]
    elif accion in ("ASIGNAR_UNKNOWN", "CANDIDATO_NUEVA_CATEGORIA"):
        categoria_final = CLASE_UNKNOWN
    if categoria_final not in clases_validas:
        raise ErrorRevision(f"{categoria_final!r} no es una categoría aprobada del catálogo.")
    if accion == "CORREGIR" and categoria_final == fila["DocumentTypePredicted"]:
        raise ErrorRevision("Para mantener la categoría sugerida usa «Confirmar».")
    if accion == "CANDIDATO_NUEVA_CATEGORIA" and not (categoria_candidata or "").strip():
        raise ErrorRevision("Escribe el nombre propuesto para la nueva categoría.")
    if motivo == "OTRO" and not notas.strip():
        raise ErrorRevision("El motivo «Otro» requiere una nota.")
    ahora = _ahora()
    with con:
        cur = con.execute(
            """INSERT INTO revisiones (DocumentID, Reviewer, ReviewedAt, Action, OriginalPrediction, OriginalProbability,
               FinalDecision, ReasonCode, Notes, NewCategoryCandidate, ModelVersion) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (document_id, revisor, ahora, accion, fila["DocumentTypePredicted"], fila["ProbabilityTop1"],
             categoria_final, motivo, notas.strip() or None, (categoria_candidata or "").strip() or None,
             fila["ModelVersion"]))
        con.execute("""UPDATE predicciones SET FinalValidatedCategory=?, ValidationStatus=?, ValidatedAt=?, ValidatedBy=?
                       WHERE DocumentID=?""", (categoria_final, ACCIONES[accion], ahora, revisor, document_id))
    return cur.lastrowid


def aprobar_para_reentrenamiento(con, revision_id: int, aprobador: str) -> None:
    """Revisión de calidad de etiqueta: solo la revisión más reciente de cada documento puede aprobarse."""
    aprobador = (aprobador or "").strip()
    if not aprobador:
        raise ErrorRevision("Indica quién aprueba.")
    fila = con.execute("SELECT DocumentID FROM revisiones WHERE id=?", (revision_id,)).fetchone()
    if fila is None:
        raise ErrorRevision(f"No existe la revisión {revision_id}")
    ultima = con.execute("SELECT MAX(id) FROM revisiones WHERE DocumentID=?", (fila["DocumentID"],)).fetchone()[0]
    if ultima != revision_id:
        raise ErrorRevision("Hay una revisión más reciente de este documento; aprueba esa.")
    with con:
        con.execute("UPDATE revisiones SET ApprovedForRetraining=1, ApprovedBy=?, ApprovedAt=? WHERE id=?",
                    (aprobador, _ahora(), revision_id))


def predicciones(con, estado: str | None = None) -> pd.DataFrame:
    q = "SELECT * FROM predicciones" + (" WHERE ValidationStatus=?" if estado else "") + " ORDER BY DocumentID"
    df = pd.read_sql_query(q, con, params=(estado,) if estado else ())
    df["RouteReasons"] = df["RouteReasons"].map(json.loads)
    return df


def revisiones(con) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM revisiones ORDER BY id DESC", con)


def correcciones_aprobadas(con) -> pd.DataFrame:
    """Ejemplos para reentrenar: la ÚLTIMA revisión de cada documento, solo si está aprobada."""
    return pd.read_sql_query(
        """SELECT p.DocumentID AS record_id, p.ExtractedText AS extracted_text, p.TextHash AS text_hash,
                  r.FinalDecision AS final_category, r.id AS revision_id
           FROM revisiones r JOIN predicciones p ON p.DocumentID = r.DocumentID
           WHERE r.id = (SELECT MAX(id) FROM revisiones r2 WHERE r2.DocumentID = r.DocumentID)
             AND r.ApprovedForRetraining = 1
           ORDER BY r.id""", con)
