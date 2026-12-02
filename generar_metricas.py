"""Regenera docs/metricas_aduanas.md y docs/metricas_aduanas.json con la evaluación agrupada por template_group.

Uso:  python generar_metricas.py
Todas las cifras del reporte salen de esta ejecución. Tarda ~1-2 minutos (muchos reentrenamientos pequeños).
"""
from __future__ import annotations

import json
import platform
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from src import evaluacion_aduanas as ev
from src.datos_aduanas import (GRUPOS_HOLDOUT_FIJO, cargar_catalogo, cargar_dataset_aduanas, particion_holdout,
                               version_dataset)
from src.model import COL_CLASE, COL_TEXTO, CONFIG_DEFECTO, PARAMS_LR, PARAMS_TFIDF, entrenar
from src.versiones import version_preprocesamiento

RAIZ = Path(__file__).resolve().parent
DOCS = RAIZ / "docs"


def md(tabla: pd.DataFrame, dec: int = 3, index: bool = True) -> str:
    return tabla.round(dec).to_markdown(index=index)


def a_json(obj):
    if isinstance(obj, pd.DataFrame):
        return json.loads(obj.reset_index().to_json(orient="records", force_ascii=False))
    if isinstance(obj, dict):
        return {k: a_json(v) for k, v in obj.items()}
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def main() -> None:
    df = cargar_dataset_aduanas()
    cat = cargar_catalogo()
    clases = sorted(df[COL_CLASE].unique())
    cfg = CONFIG_DEFECTO

    oofs = [ev.predicciones_agrupadas(df, s) for s in ev.SEMILLAS]
    m42 = ev.metricas(oofs[0], clases)
    reps = pd.DataFrame([{"semilla": s, **{k: v for k, v in ev.metricas(o, clases).items()
                                           if k in ("accuracy", "f1_macro", "f1_weighted", "unknown_precision",
                                                    "unknown_recall")}} for s, o in zip(ev.SEMILLAS, oofs)])
    pliegues = ev.por_pliegue(pd.concat(oofs), clases)
    oofs_sm = [ev.predicciones_agrupadas(df, s, transformar=ev.quitar_marcas_sinteticas) for s in ev.SEMILLAS]
    reps_sm = pd.DataFrame([{"semilla": s, **{k: v for k, v in ev.metricas(o, clases).items()
                                              if k in ("accuracy", "f1_macro", "unknown_recall")}}
                            for s, o in zip(ev.SEMILLAS, oofs_sm)])
    aleatorio = ev.split_aleatorio(df)

    tabla = ev.barrido(oofs, cfg)
    rec = ev.recomendar(tabla)
    cfg_rec = replace(cfg, umbral=rec["umbral"], margen_minimo=rec["margen"], max_prob_unknown=rec["max_p_unknown"])
    coincide = cfg_rec == cfg
    ruteo_defecto = pd.DataFrame([{"semilla": s, **ev.resumen_ruteo(o, ev.aplicar_ruteo(o, cfg))}
                                  for s, o in zip(ev.SEMILLAS, oofs)])
    fp_070 = ev.fp_por_par(oofs, replace(cfg, umbral=0.70))
    fp_075 = ev.fp_por_par(oofs, replace(cfg, umbral=0.75))
    rel, ece = ev.confiabilidad(pd.concat(oofs))
    cal = ev.comparar_calibracion(df)
    loto = ev.dejar_una_familia_fuera(df, cfg)
    ho = ev.holdout_fijo(df, cfg)
    sensC = ev.sensibilidad_C(df)
    idioma = ev.por_idioma(oofs)
    vocab = pd.concat(oofs).groupby("real")[["cobertura", "tokens_conocidos", "n_tokens"]].agg(["min", "median"])

    tr, _ = particion_holdout(df)
    pipe = entrenar(tr)
    ms = ev.tiempo_prediccion(pipe, df[COL_TEXTO])

    versiones = {"DatasetVersion": version_dataset(), "LabelCatalogVersion": cat.version,
                 "PreprocessingVersion": version_preprocesamiento(), "ThresholdVersion": cfg.version}
    entorno = {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
               "generado": datetime.now().isoformat(timespec="seconds")}

    # --------------------------------------------------------------- JSON
    salida = {"advertencia": ev.ADVERTENCIA, "versiones": versiones, "entorno": entorno,
              "configuracion_ruteo": cfg.como_dict(), "hiperparametros": {"tfidf": str(PARAMS_TFIDF), "lr": PARAMS_LR},
              "evaluacion_agrupada": {"metodo": f"StratifiedGroupKFold({ev.N_PLIEGUES}) por template_group",
                                      "semillas": list(ev.SEMILLAS), "semilla_42": {k: v for k, v in m42.items()},
                                      "repeticiones": reps, "pliegues": pliegues},
              "sensibilidad_sin_marcas_sinteticas": reps_sm, "contraste_split_aleatorio": aleatorio,
              "barrido_umbral_margen": tabla, "recomendacion": rec, "config_defecto_coincide": coincide,
              "ruteo_config_defecto": ruteo_defecto, "fp_criticos_umbral_070": fp_070, "fp_criticos_umbral_075": fp_075,
              "confiabilidad": {"tabla": rel, "ece": ece}, "calibracion": cal,
              "dejar_una_familia_fuera": loto, "holdout_fijo": {"grupos": list(GRUPOS_HOLDOUT_FIJO), **ho},
              "sensibilidad_C": sensC, "por_idioma": idioma, "tiempo_prediccion_ms": ms}
    (DOCS / "metricas_aduanas.json").write_text(json.dumps(a_json(salida), ensure_ascii=False, indent=1),
                                                encoding="utf-8")

    # --------------------------------------------------------------- Markdown
    vista_umbral = tabla[(tabla.margen == cfg.margen_minimo) & (tabla.max_p_unknown == cfg.max_prob_unknown)]
    vista_margen = tabla[tabla.umbral.isin([0.60, 0.70, 0.75, 0.80]) & (tabla.max_p_unknown == cfg.max_prob_unknown)]
    vista_ood = tabla[tabla.umbral.isin([0.40, 0.50, 0.70]) & (tabla.margen == 0.0)]
    cols = ["umbral", "margen", "max_p_unknown", "cobertura_a_media", "cobertura_a_min", "exactitud_a_media",
            "ruta_b_media", "fp_criticos_total", "fp_criticos_max", "fp_ood_total"]
    L = [
        "# Métricas del clasificador aduanero (Fase 1)", "",
        f"> **{ev.ADVERTENCIA}**", ">",
        "> Ninguna cifra de este documento debe citarse como desempeño esperado con documentos reales.", "",
        "Generado por `python generar_metricas.py` (no editar a mano). Datos crudos: [metricas_aduanas.json](metricas_aduanas.json).", "",
        f"Versiones: {', '.join(f'`{k}={v}`' for k, v in versiones.items())}. "
        f"Entorno: Python {entorno['python']}, scikit-learn {entorno['scikit-learn']}, generado {entorno['generado']}.", "",
        "## 1. Datos y método", "",
        f"- {len(df)} documentos sintéticos, {df['template_group'].nunique()} familias de plantilla (5 variaciones casi idénticas cada una), "
        f"clases: {', '.join(f'{k} {v}' for k, v in df[COL_CLASE].value_counts().items())}.",
        f"- Modelo: `TfidfVectorizer(preprocessor=normalizar, {PARAMS_TFIDF})` + `LogisticRegression({PARAMS_LR})`. "
        "Mismos hiperparámetros que el prototipo; no se re-ajustaron (ver §8).",
        f"- **Evaluación agrupada:** `StratifiedGroupKFold(n_splits={ev.N_PLIEGUES}, shuffle=True)` por `template_group`, repetida con "
        f"{len(ev.SEMILLAS)} semillas {list(ev.SEMILLAS)}. En cada pliegue se verifica que ningún grupo esté en entrenamiento y prueba "
        "(`asegurar_sin_fuga`, falla con `FugaDePlantilla`). Con 3 familias por clase, cada pliegue entrena con 2 familias de cada clase y prueba con la tercera.",
        "",
        "## 2. Resultados agrupados", "",
        "### Por repetición (cada documento predicho una vez por repetición)", "",
        md(reps.set_index("semilla")), "",
        f"Media ± desviación: exactitud {reps.accuracy.mean():.3f} ± {reps.accuracy.std():.3f} · "
        f"F1 macro {reps.f1_macro.mean():.3f} ± {reps.f1_macro.std():.3f} · "
        f"F1 ponderado {reps.f1_weighted.mean():.3f} ± {reps.f1_weighted.std():.3f}.", "",
        "### Por pliegue (alta varianza esperada)", "",
        md(pliegues, index=False), "",
        f"F1 macro por pliegue: mín {pliegues.f1_macro.min():.3f}, máx {pliegues.f1_macro.max():.3f}, "
        f"desviación {pliegues.f1_macro.std():.3f}. El mismo procedimiento pasa de {pliegues.f1_macro.min():.2f} a {pliegues.f1_macro.max():.2f} según qué familias queden fuera: "
        "la cifra agregada esconde mucha dependencia de la plantilla.", "",
        "### Por clase (semilla 42)", "",
        md(m42["por_clase"]), "",
        f"**UNKNOWN_OR_OUT_OF_DOMAIN:** precision {m42['unknown_precision']:.3f}, recall {m42['unknown_recall']:.3f} (semilla 42). "
        f"En las 5 repeticiones: recall {reps.unknown_recall.min():.3f}–{reps.unknown_recall.max():.3f}, "
        f"precision {reps.unknown_precision.min():.3f}–{reps.unknown_precision.max():.3f}.", "",
        "### Matriz de confusión (semilla 42; filas = real, columnas = predicha)", "",
        md(m42["matriz"]), "",
        "### Exactitud por idioma (5 repeticiones)", "",
        md(idioma, index=False), "",
        "El idioma está confundido con la clase en este dataset: PEDIMENTO es 100 % ES, CARTA_PORTE no tiene EN, "
        "PACKING_LIST y BILL_OF_LADING_OR_WAYBILL no tienen ES. Un pedimento en inglés o una lista de empaque en español "
        "nunca se ha visto; el modelo puede estar usando el idioma como atajo.", "",
        "## 3. ¿Resultados demasiado buenos? Controles de fuga", "",
        f"- **Contraste con split aleatorio (inválido a propósito):** StratifiedKFold sin grupos da exactitud {aleatorio['accuracy']:.3f} y "
        f"F1 macro {aleatorio['f1_macro']:.3f}, frente a {reps.f1_macro.mean():.3f} agrupado. Esa diferencia es la inflación que produce "
        "dejar variaciones de la misma plantilla en ambos lados.",
        f"- **Marcas sintéticas:** el aviso «SYNTHETIC - NOT VALID FOR COMMERCIAL, TAX, TRANSPORT, OR CUSTOMS USE» aparece en 9 de 15 "
        "familias aduaneras y en ninguna fuera de dominio. Re-evaluado quitando esas marcas (`quitar_marcas_sinteticas`, solo para este análisis):", "",
        md(reps_sm.set_index("semilla")), "",
        f"F1 macro medio sin marcas {reps_sm.f1_macro.mean():.3f} vs. {reps.f1_macro.mean():.3f} con marcas: el aviso no es lo que sostiene "
        "el resultado. No hay un 100 % que investigar; el resultado agrupado es mediocre y muy variable, lo cual es coherente con tener 2 familias de entrenamiento por clase.", "",
        "## 4. Dejar una familia de plantilla fuera (plantilla nueva de una clase conocida)", "",
        "Para cada `template_group`: entrenar con las otras 21 familias y predecir las 5 variaciones de la familia excluida. "
        f"Ruteo con la configuración por defecto (`{cfg.version}`).", "",
        md(loto, index=False), "",
        f"Familias con 0/5 aciertos: {', '.join(loto.loc[loto.exactitud == 0, 'template_group']) or 'ninguna'}. "
        f"Documentos enviados a Ruta A con clase equivocada: {int(loto.ruta_a_erronea.sum())} "
        f"({', '.join(loto.loc[loto.ruta_a_erronea > 0, 'template_group']) or '—'}). "
        "Aun con el umbral recomendado, una familia nueva puede producir errores con confianza ≥ umbral: "
        "el umbral elegido en §5 no garantiza 0 FP críticos ante plantillas no vistas.", "",
        "## 5. Barrido de umbral, margen y regla fuera de dominio", "",
        "Se aplican **todas** las reglas de Ruta A de `model.decidir_ruta` a las predicciones fuera de pliegue de las 5 repeticiones "
        f"(5 × {len(df)} = {5 * len(df)} predicciones). Parámetros fijos durante el barrido: min_tokens={cfg.min_tokens}, "
        f"min_tokens_conocidos={cfg.min_tokens_conocidos}, min_cobertura_vocab={cfg.min_cobertura_vocab}.", "",
        "- *FP crítico* = documento en Ruta A con clase equivocada. *fp_ood* = documento fuera de dominio archivado como clase aduanera.",
        "- `fp_criticos_total` suma las 5 repeticiones; `fp_criticos_max` es el peor caso de una repetición.", "",
        f"### Por umbral (margen = {cfg.margen_minimo}, max_p_unknown = {cfg.max_prob_unknown})", "",
        md(vista_umbral[cols], index=False), "",
        "### Efecto del margen", "",
        md(vista_margen[cols], index=False), "",
        "### Efecto de la regla fuera de dominio (max_p_unknown; 1.01 = desactivada)", "",
        md(vista_ood[cols], index=False), "",
        "### Falsos positivos críticos por par de clases", "",
        "Con umbral 0.70 (valor inicial del roadmap):", "", md(fp_070, index=False), "",
        "Con umbral 0.75:", "", md(fp_075, index=False), "",
        "### Recomendación", "",
        f"Regla de decisión (`evaluacion_aduanas.recomendar`): {rec['criterio']}; entre las {rec['n_candidatas']} combinaciones que la cumplen, "
        "la mayor cobertura media de Ruta A; empates a favor de la opción más conservadora. La tolerancia de 0 FP críticos es un supuesto "
        "técnico: el negocio debe aprobar la tolerancia real.", "",
        f"**Recomendado: umbral {rec['umbral']:.2f}, margen mínimo {rec['margen']:.2f}, max_p_unknown {rec['max_p_unknown']:.2f}** → "
        f"cobertura de Ruta A media {rec['cobertura_a_media']:.1%} (mínimo {rec['cobertura_a_min']:.1%}), exactitud en Ruta A "
        f"{rec['exactitud_a_media']:.1%}, {rec['ruta_b_media']:.1f} de {len(df)} documentos a revisión humana.", "",
        f"`CONFIG_DEFECTO` en `src/model.py` {'coincide' if coincide else '**NO coincide**'} con esta recomendación.", "",
        "Lectura honesta: la mayoría de los errores con alta confianza (tablas de arriba) son la frontera CARTA_PORTE ↔ BILL_OF_LADING_OR_WAYBILL "
        "(familias bilingües con vocabulario de transporte compartido; una de ellas se titula «CARTA DE PORTE INTERNA» y está etiquetada como guía). "
        "y, en menor medida, PACKING_LIST → COMMERCIAL_INVOICE. Esos errores ocurren con probabilidad 0.7–0.8 y margen amplio, por lo que **ni el margen ni la regla fuera de dominio los detienen**; "
        "solo un umbral alto lo hace, a costa de automatizar muy poco. Con estos datos la Ruta A es casi simbólica: el sistema funciona "
        "en la práctica como un asistente de clasificación para revisión humana. El margen y max_p_unknown no cambian el resultado con umbral "
        "≥ 0.55; se fijan en el valor más conservador del empate por si el umbral se baja desde la interfaz.", "",
        "### Reglas de vocabulario y longitud (cómo se fijaron)", "",
        "Distribución en las predicciones fuera de pliegue (cobertura = fracción de tokens normalizados presentes en el vocabulario del modelo que hizo la predicción):", "",
        md(vocab, 2), "",
        f"`min_cobertura_vocab={cfg.min_cobertura_vocab}` y `min_tokens_conocidos={cfg.min_tokens_conocidos}` quedan por debajo del mínimo "
        "observado en documentos aduaneros de familias no vistas, para no bloquear documentos conocidos; los documentos fuera de dominio "
        "suelen caer por debajo. "
        f"`min_tokens={cfg.min_tokens}` (tras quitar stopwords y tokens de 1–2 letras) está muy por debajo del "
        "documento más corto del dataset y sirve para fragmentos o extracciones fallidas. Advertencia: la cobertura de documentos aduaneros "
        "está inflada por nombres de empresa, códigos de producto y lugares que se repiten entre familias sintéticas.", "",
        "## 6. Calibración", "",
        f"Tabla de confiabilidad (5 repeticiones, confianza top-1 vs. exactitud observada). ECE = {ece:.3f}.", "",
        md(rel), "",
        "Brecha negativa = el modelo es **subconfiado** (acierta más de lo que su probabilidad indica) en casi todos los intervalos; "
        "la probabilidad no es una garantía calibrada en ningún sentido.", "",
    ]
    if cal["estado"] == "EVALUADO":
        L += [f"**Comparación opcional con `CalibratedClassifierCV`** ({cal['metodo']}; semilla 42). {cal['nota']}", "",
              md(pd.DataFrame({k: cal[k] for k in ("sin_calibrar", "calibrado")})), "",
              "La calibración sigmoide no mejora (ECE, log-loss y Brier empeoran): con ~5 documentos por clase en cada calibrador interno "
              "no hay datos para calibrar. **No se usa en producción.**" if cal["calibrado"]["ece"] >= cal["sin_calibrar"]["ece"] else
              "La calibración mejora en este experimento, pero con tan pocos datos no se adopta sin datos reales.", ""]
    else:
        L += [f"**Calibración opcional: NOT_EVALUATED** — {cal['motivo']}.", ""]
    L += [
        "## 7. Holdout fijo (modelo base de la aplicación)", "",
        f"Grupos del holdout fijo (fijados antes de ver resultados: 2.ª familia de cada clase + 2 fuera de dominio): {', '.join(GRUPOS_HOLDOUT_FIJO)}. "
        f"El modelo de la app se entrena con los otros {df['template_group'].nunique() - len(GRUPOS_HOLDOUT_FIJO)} grupos "
        "y este holdout es la referencia de la compuerta de reentrenamiento.", "",
        f"Exactitud {ho['accuracy']:.3f} · F1 macro {ho['f1_macro']:.3f} · UNKNOWN recall {ho['unknown_recall']:.3f} · "
        f"Ruta A {ho['n_ruta_a']}/{ho['n']}" + (f" con exactitud {ho['exactitud_a']:.3f}" if ho['n_ruta_a'] else "") +
        f" · FP críticos {ho['fp_criticos']}. Nota: CARTA_PORTE_INTL_BI está en el holdout, así que el modelo de la app no ha visto "
        "ninguna Carta Porte bilingüe/internacional y la confunde con guía.", "",
        md(ho["por_clase"]), "",
        md(ho["matriz"]), "",
        "## 8. Sensibilidad a C (solo informativa, no se usó para elegir)", "",
        md(sensC, index=False), "",
        "Se mantiene C=20 del prototipo. Elegir C con estas mismas predicciones sería ajustar al conjunto de evaluación.", "",
        "## 9. Tiempo de predicción", "",
        f"{ms:.2f} ms promedio por documento con `model.predecir` (incluye reglas de ruteo), {len(df)} documentos, en la máquina de desarrollo.", "",
        "## 10. Criterios del roadmap no evaluables con estos datos", "",
        "| Criterio | Estado | Motivo |", "|---|---|---|",
        "| Tasa de corrección tras revisión humana | NOT_EVALUATED | No hay revisiones reales todavía; la app la registra (tabla `revisiones`). |",
        "| Split temporal (entrenar con fechas anteriores) | NOT_EVALUATED | El dataset no tiene fecha de documento. |",
        "| Plantilla nueva de una clase conocida con documentos reales | NOT_EVALUATED | Solo se aproxima con §4 (familias sintéticas). |",
        "| ≥ 30 ejemplos representativos por clase | NO CUMPLE | 15 sintéticos por clase. |",
        "| Clases INVENTORY_REPORT, WAREHOUSE_RECEIPT, PERMIT_OR_CERTIFICATE, PROOF_OF_DELIVERY | POSTPONED | 0 ejemplos. |",
        "| Holdout final separado de validación y entrenamiento | PARCIAL | El holdout fijo (§7) no se usó para elegir umbral, pero sus familias sí participan en la validación cruzada de §2–§5. |",
        "",
        "## Reproducir", "", "```bash", "python generar_metricas.py      # regenera este archivo y metricas_aduanas.json", "```",
    ]
    (DOCS / "metricas_aduanas.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    if not coincide:
        print(f"\nAVISO: CONFIG_DEFECTO no coincide con la recomendación: {cfg_rec}")


if __name__ == "__main__":
    main()
