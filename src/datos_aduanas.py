"""Carga y validación del dataset aduanero (synthetic_customs_dataset_v1) y del catálogo de etiquetas.

El cargador construye un DataFrame con las columnas que exige el roadmap
(phase_1_document_classification/dataset_and_labeling.md) y falla en voz alta si los datos no
cumplen las validaciones mínimas. Nada se corrige en silencio.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .versiones import version_archivos

RAIZ = Path(__file__).resolve().parent.parent
DIR_DATASET = RAIZ / "data" / "customs_v1"
RUTA_CATALOGO = DIR_DATASET / "label_catalog.json"

CLASE_UNKNOWN = "UNKNOWN_OR_OUT_OF_DOMAIN"

# Columnas requeridas por el roadmap + las del generador que se usan en la evaluación.
COLUMNAS_ROADMAP = ["record_id", "file_name", "extracted_text", "final_category", "language", "document_date",
                    "source_type", "template_group", "is_synthetic", "is_out_of_domain", "labeler", "label_date",
                    "review_status", "notes"]
COLUMNAS_EXTRA = ["template_id", "difficulty", "has_explicit_title", "source_text_hash"]


# Holdout fijo para la compuerta de reentrenamiento: la 2.ª familia de plantilla de cada clase + 2 familias
# fuera de dominio. Se fijó ANTES de ver resultados (regla: segunda plantilla por clase). El modelo base de la
# app se entrena SIN estos grupos para que la comparación activo vs. candidato sea sobre datos no vistos.
GRUPOS_HOLDOUT_FIJO = (
    "PEDIMENTO_MULTILINE_ES", "INVOICE_MX_ES", "PACKING_PALLET_BI", "AWB_AIR_EN", "CARTA_PORTE_INTL_BI",
    "UNKNOWN_MEETING_BI", "UNKNOWN_QUOTE_BI",
)


def particion_holdout(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(entrenamiento, holdout fijo) por template_group; ningún grupo queda en ambos."""
    es_h = df["template_group"].isin(GRUPOS_HOLDOUT_FIJO)
    return df[~es_h].reset_index(drop=True), df[es_h].reset_index(drop=True)


class ErrorValidacionDatos(ValueError):
    """El dataset no cumple una validación obligatoria. El mensaje lista todos los problemas."""


@dataclass(frozen=True)
class Catalogo:
    version_declarada: str          # catalog_version escrito en el archivo
    version: str                    # versión derivada: declarada + hash del contenido
    clases: list[dict]

    @property
    def activas(self) -> list[str]:
        return [c["label"] for c in self.clases if c["status"] == "ACTIVE"]

    @property
    def pospuestas(self) -> list[str]:
        return [c["label"] for c in self.clases if c["status"] == "POSTPONED"]

    def clase(self, label: str) -> dict:
        return next(c for c in self.clases if c["label"] == label)


def cargar_catalogo(ruta: Path = RUTA_CATALOGO) -> Catalogo:
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    estados = {c["status"] for c in datos["clases"]}
    if not estados <= {"ACTIVE", "POSTPONED"}:
        raise ErrorValidacionDatos(f"Estados de clase no válidos en el catálogo: {estados}")
    if CLASE_UNKNOWN not in [c["label"] for c in datos["clases"] if c["status"] == "ACTIVE"]:
        raise ErrorValidacionDatos(f"El catálogo debe tener {CLASE_UNKNOWN} activa.")
    version = version_archivos([ruta], datos["catalog_version"])
    return Catalogo(datos["catalog_version"], version, datos["clases"])


def _a_bool(serie: pd.Series) -> pd.Series:
    mapa = {"true": True, "false": False}
    return serie.astype(str).str.strip().str.lower().map(mapa)


def cargar_dataset_aduanas(directorio: Path = DIR_DATASET, catalogo: Catalogo | None = None) -> pd.DataFrame:
    """Lee metadata.csv (UTF-8 con BOM) y los .txt de documents/. Valida antes de devolver.

    Validaciones: archivo existe, texto no vacío, record_id único, etiqueta en el catálogo y ACTIVE,
    is_synthetic verdadero en todas las filas (este dataset es 100 % sintético; si llega una fila real
    mezclada, debe entrar por otro proceso con su propia bandera)."""
    directorio = Path(directorio)
    catalogo = catalogo or cargar_catalogo()
    meta = pd.read_csv(directorio / "metadata.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    errores: list[str] = []

    faltan = [c for c in ["record_id", "file_name", "final_category", "language", "template_group",
                          "is_synthetic", "is_out_of_domain", "review_status"] if c not in meta.columns]
    if faltan:
        raise ErrorValidacionDatos(f"Faltan columnas en metadata.csv: {faltan}")

    dup = meta.loc[meta["record_id"].duplicated(keep=False), "record_id"].unique().tolist()
    if dup:
        errores.append(f"record_id duplicado: {dup}")

    textos = []
    for r in meta.itertuples():
        ruta = directorio / "documents" / r.file_name
        if not ruta.is_file():
            errores.append(f"{r.record_id}: no existe el archivo {r.file_name}")
            textos.append("")
            continue
        try:
            t = ruta.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errores.append(f"{r.record_id}: {r.file_name} no es UTF-8 válido")
            t = ""
        if not t.strip():
            errores.append(f"{r.record_id}: texto vacío")
        textos.append(t)
    meta["extracted_text"] = textos

    validas = set(catalogo.activas)
    fuera = meta.loc[~meta["final_category"].isin(validas), ["record_id", "final_category"]]
    for r in fuera.itertuples():
        motivo = "POSTPONED en el catálogo" if r.final_category in catalogo.pospuestas else "no está en el catálogo"
        errores.append(f"{r.record_id}: etiqueta {r.final_category!r} {motivo}")

    meta["is_synthetic"] = _a_bool(meta["is_synthetic"])
    meta["is_out_of_domain"] = _a_bool(meta["is_out_of_domain"])
    no_sint = meta.loc[meta["is_synthetic"] != True, "record_id"].tolist()  # noqa: E712 (incluye NaN)
    if no_sint:
        errores.append(f"is_synthetic no es verdadero en: {no_sint}")
    incoh = meta.loc[meta["is_out_of_domain"] != (meta["final_category"] == CLASE_UNKNOWN), "record_id"].tolist()
    if incoh:
        errores.append(f"is_out_of_domain no coincide con la etiqueta {CLASE_UNKNOWN} en: {incoh}")

    if errores:
        raise ErrorValidacionDatos(f"{len(errores)} problema(s) en el dataset:\n- " + "\n- ".join(errores))

    # Columnas del roadmap que el generador no trae: se llenan con valores explícitos, no inventados.
    meta["document_date"] = pd.NA                                    # el dataset no tiene fechas de documento
    meta["source_type"] = "SYNTHETIC_GENERATOR"
    meta["labeler"] = "generator " + meta.get("generator_version", pd.Series("?", index=meta.index))
    meta["label_date"] = meta.get("created_at", pd.Series(pd.NA, index=meta.index))
    meta["notes"] = meta.get("variation_notes", pd.Series("", index=meta.index))
    for c in COLUMNAS_EXTRA:
        if c not in meta.columns:
            meta[c] = pd.NA
    return meta[COLUMNAS_ROADMAP + COLUMNAS_EXTRA].reset_index(drop=True)


def version_dataset(directorio: Path = DIR_DATASET) -> str:
    """Hash de metadata.csv + todos los documentos: cambia si cambia cualquier texto o etiqueta."""
    directorio = Path(directorio)
    archivos = [directorio / "metadata.csv", *sorted((directorio / "documents").glob("*.txt"))]
    return version_archivos(archivos, "customs_v1")
