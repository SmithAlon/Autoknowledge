"""Modelo base, reentrenamiento con correcciones aprobadas y compuerta de activación.

Compuerta (shared_governance/model_and_data_versioning.md), versión mínima:
1. solo entran revisiones con ApprovedForRetraining = 1;
2. se crea una versión NUEVA en models/ (no se sobrescribe la activa);
3. candidato y activo se comparan en el holdout fijo (datos_aduanas.GRUPOS_HOLDOUT_FIJO);
4. se bloquea si baja el F1 macro, baja el recall de UNKNOWN o suben los FP críticos;
   las bajadas de recall por clase se listan para que la persona las acepte explícitamente;
5. activar es un paso explícito; la versión anterior queda en disco (rollback).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import registro_modelos as reg
from .datos_aduanas import Catalogo, particion_holdout, version_dataset
from .evaluacion_aduanas import evaluar_en
from .model import COL_CLASE, COL_ID, COL_TEXTO, CONFIG_DEFECTO, ConfigRuteo, entrenar
from .versiones import hash_json, version_preprocesamiento


# Similitud coseno (TF-IDF) a partir de la cual una corrección se considera casi duplicado del holdout fijo.
SIMILITUD_MAX_HOLDOUT = 0.90


class SinCorreccionesAprobadas(RuntimeError):
    pass


def _similitud_max_con_holdout(textos: list[str], holdout: list[str]):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from .nlp import normalizar
    v = TfidfVectorizer(preprocessor=normalizar).fit(list(holdout) + list(textos))
    return cosine_similarity(v.transform(textos), v.transform(holdout)).max(axis=1)


def _resumen(m: dict) -> dict:
    return {"accuracy": m["accuracy"], "f1_macro": m["f1_macro"], "unknown_recall": m["unknown_recall"],
            "fp_criticos": m["fp_criticos"], "cobertura_a": m["cobertura_a"],
            "recall_por_clase": m["por_clase"]["recall"].round(4).to_dict()}


def asegurar_modelo_base(df: pd.DataFrame, catalogo: Catalogo, cfg: ConfigRuteo = CONFIG_DEFECTO,
                         directorio: Path = reg.DIR_MODELOS) -> str:
    """Si no hay modelo activo, entrena el base (sin el holdout fijo), lo guarda y lo activa."""
    activa = reg.version_activa(directorio)
    if activa:
        return activa
    tr, ho = particion_holdout(df)
    pipe = entrenar(tr)
    m = evaluar_en(pipe, ho, cfg, catalogo.activas)
    man = reg.guardar(pipe, {"DatasetVersion": version_dataset(), "LabelCatalogVersion": catalogo.version,
                             "PreprocessingVersion": version_preprocesamiento(), "origen": "base",
                             "n_entrenamiento": len(tr), "n_correcciones": 0,
                             "holdout": _resumen(m), "ThresholdVersion_evaluacion": cfg.version}, directorio)
    reg.activar(man["ModelVersion"], "sistema (modelo base)", directorio)
    return man["ModelVersion"]


def datos_reentrenamiento(df: pd.DataFrame, aprobadas: pd.DataFrame, catalogo: Catalogo) -> tuple[pd.DataFrame, list[str]]:
    """Entrenamiento base + correcciones aprobadas. Se excluyen (y se informan) las que contaminarían el holdout
    (texto idéntico o casi duplicado de un documento del holdout) o tienen una etiqueta fuera del catálogo activo."""
    if aprobadas.empty:
        raise SinCorreccionesAprobadas("No hay correcciones aprobadas para reentrenamiento.")
    tr, ho = particion_holdout(df)
    hashes_ho = set(ho["source_text_hash"])
    excluidas = []
    ok = []
    sims = _similitud_max_con_holdout(aprobadas["extracted_text"].tolist(), ho[COL_TEXTO].tolist())
    for r, s in zip(aprobadas.itertuples(), sims):
        if r.text_hash in hashes_ho:
            excluidas.append(f"{r.record_id}: texto idéntico a un documento del holdout fijo")
        elif s >= SIMILITUD_MAX_HOLDOUT:
            excluidas.append(f"{r.record_id}: casi duplicado de un documento del holdout fijo (similitud {s:.2f})")
        elif r.final_category not in catalogo.activas:
            excluidas.append(f"{r.record_id}: etiqueta {r.final_category} no activa")
        else:
            ok.append({COL_ID: r.record_id, COL_TEXTO: r.extracted_text, COL_CLASE: r.final_category})
    if not ok:
        raise SinCorreccionesAprobadas("Ninguna corrección aprobada es utilizable: " + "; ".join(excluidas))
    return pd.concat([tr[[COL_ID, COL_TEXTO, COL_CLASE]], pd.DataFrame(ok)], ignore_index=True), excluidas


def entrenar_candidato(df: pd.DataFrame, aprobadas: pd.DataFrame, catalogo: Catalogo,
                       cfg: ConfigRuteo = CONFIG_DEFECTO, directorio: Path = reg.DIR_MODELOS) -> dict:
    """Entrena y guarda una versión candidata (NO la activa) y la compara con la activa en el holdout fijo."""
    datos, excluidas = datos_reentrenamiento(df, aprobadas, catalogo)
    _, ho = particion_holdout(df)
    activa = reg.version_activa(directorio)
    pipe_act, _ = reg.cargar(activa, directorio)
    pipe_new = entrenar(datos)
    m_act, m_new = evaluar_en(pipe_act, ho, cfg, catalogo.activas), evaluar_en(pipe_new, ho, cfg, catalogo.activas)
    ids_corr = sorted(set(datos[COL_ID]) - set(particion_holdout(df)[0][COL_ID]))
    man = reg.guardar(pipe_new, {
        "DatasetVersion": f"{version_dataset()}+corr-{hash_json(datos[[COL_ID, COL_TEXTO, COL_CLASE]].values.tolist())}",
        "LabelCatalogVersion": catalogo.version, "PreprocessingVersion": version_preprocesamiento(),
        "origen": "reentrenamiento", "basado_en": activa, "n_entrenamiento": len(datos),
        "n_correcciones": len(ids_corr), "correcciones": ids_corr, "excluidas": excluidas,
        "holdout": _resumen(m_new), "ThresholdVersion_evaluacion": cfg.version}, directorio)
    comp = comparar(_resumen(m_act), _resumen(m_new))
    reg.actualizar_manifiesto(man["ModelVersion"], {"comparacion_con": activa, "compuerta": comp}, directorio)
    return {"candidata": man["ModelVersion"], "activa": activa, "excluidas": excluidas, **comp}


def comparar(act: dict, new: dict) -> dict:
    bloqueos, avisos = [], []
    if new["f1_macro"] < act["f1_macro"]:
        bloqueos.append(f"F1 macro baja {act['f1_macro']:.3f} → {new['f1_macro']:.3f}")
    if new["unknown_recall"] < act["unknown_recall"]:
        bloqueos.append(f"Recall de UNKNOWN baja {act['unknown_recall']:.3f} → {new['unknown_recall']:.3f}")
    if new["fp_criticos"] > act["fp_criticos"]:
        bloqueos.append(f"FP críticos en Ruta A suben {act['fp_criticos']} → {new['fp_criticos']}")
    for c, r in act["recall_por_clase"].items():
        r2 = new["recall_por_clase"].get(c, 0.0)
        if r2 < r:
            avisos.append(f"Recall de {c} baja {r:.2f} → {r2:.2f}")
    return {"activa_metricas": act, "candidata_metricas": new, "bloqueos": bloqueos,
            "regresiones_por_clase": avisos, "puede_activarse": not bloqueos}


def activar_candidata(version: str, activado_por: str, acepta_regresiones: bool,
                      directorio: Path = reg.DIR_MODELOS) -> None:
    _, man = reg.cargar(version, directorio)
    comp = man.get("compuerta")
    if comp is None:
        raise RuntimeError("La versión no tiene comparación con el holdout fijo; no se puede activar.")
    if comp["bloqueos"]:
        raise RuntimeError("La compuerta bloquea esta versión: " + "; ".join(comp["bloqueos"]))
    if comp["regresiones_por_clase"] and not acepta_regresiones:
        raise RuntimeError("Hay regresiones por clase; deben aceptarse explícitamente.")
    reg.activar(version, activado_por, directorio)
