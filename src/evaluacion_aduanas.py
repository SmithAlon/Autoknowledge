"""Evaluación agrupada por template_group del clasificador aduanero.

Ningún template_group aparece a la vez en entrenamiento y prueba (asegurar_sin_fuga lo verifica en cada
pliegue y falla si ocurre). Con 3 familias de plantilla por clase los resultados tienen alta varianza: por
eso se reportan pliegue por pliegue y en varias repeticiones con distinta semilla.

ADVERTENCIA: el dataset es 100 % sintético y limitado a pocas plantillas. Ninguna métrica de este módulo
representa desempeño en producción.
"""
from __future__ import annotations

import re
import time
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold

from .datos_aduanas import CLASE_UNKNOWN, particion_holdout
from .model import (COL_CLASE, COL_ID, COL_TEXTO, CONFIG_DEFECTO, ConfigRuteo, cobertura_vocabulario,
                    crear_pipeline, decidir_ruta, entrenar, predecir)
from .nlp import limpiar

ADVERTENCIA = ("⚠️ Dataset sintético, métricas no representan desempeño en producción. "
               "110 documentos generados a partir de 22 familias de plantilla (3 por clase de documento); "
               "las variaciones dentro de una familia solo cambian números y pocas palabras.")

SEMILLAS = (42, 7, 123, 2024, 31337)
N_PLIEGUES = 3                       # 3 familias por clase -> cada pliegue de prueba tiene ~1 familia por clase
UMBRALES = tuple(round(x, 2) for x in np.arange(0.40, 0.951, 0.05))
MARGENES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)
MAX_P_UNKNOWN = (0.10, 0.15, 0.20, 0.30, 1.01)   # 1.01 = regla fuera de dominio desactivada


class FugaDePlantilla(AssertionError):
    """Un template_group quedó en entrenamiento y prueba a la vez."""


def asegurar_sin_fuga(grupos_train, grupos_test) -> None:
    comun = set(grupos_train) & set(grupos_test)
    if comun:  # no se usa `assert` para que no desaparezca con python -O
        raise FugaDePlantilla(f"Fuga de plantilla: {sorted(comun)} en entrenamiento y prueba.")


_MARCAS = re.compile(r"(synthetic\s*-\s*not valid for commercial, tax, transport, or customs use"
                     r"|\bsynthetic\b|\bsint[eé]tic[oa]s?\b|\btest\b|\bprueba\b|\bficticia\b|\bfictional\b"
                     r"|\bn[o0]t valid\b|\bno v[aá]lido\b)", re.IGNORECASE)


def quitar_marcas_sinteticas(texto: str) -> str:
    """Solo para el análisis de sensibilidad: elimina el aviso y las palabras que delatan el origen sintético
    (el aviso largo aparece en 9 de 15 familias aduaneras y en ninguna fuera de dominio)."""
    return _MARCAS.sub(" ", texto)


# ---------------------------------------------------------------- predicciones fuera de pliegue
def predicciones_agrupadas(df: pd.DataFrame, semilla: int = 42, n_pliegues: int = N_PLIEGUES,
                           C: float | None = None, transformar=None) -> pd.DataFrame:
    """Una predicción por documento, hecha por un modelo que no vio su familia de plantilla."""
    textos = df[COL_TEXTO].map(transformar) if transformar else df[COL_TEXTO]
    y, g = df[COL_CLASE].to_numpy(), df["template_group"].to_numpy()
    clases = sorted(set(y))
    cv = StratifiedGroupKFold(n_splits=n_pliegues, shuffle=True, random_state=semilla)
    filas = []
    for k, (tr, te) in enumerate(cv.split(textos, y, g)):
        asegurar_sin_fuga(g[tr], g[te])
        pipe = crear_pipeline(C).fit(textos.iloc[tr], y[tr])
        P = np.zeros((len(te), len(clases)))
        P[:, [clases.index(c) for c in pipe.classes_]] = pipe.predict_proba(textos.iloc[te])
        for j, i in enumerate(te):
            orden = np.argsort(P[j])[::-1]
            n_tok_vec, conocidos, cob = cobertura_vocabulario(pipe, textos.iloc[i])
            filas.append({COL_ID: df[COL_ID].iloc[i], "grupo": g[i], "idioma": df["language"].iloc[i],
                          "real": y[i], "pred": clases[orden[0]], "top2": clases[orden[1]],
                          "p1": P[j, orden[0]], "p2": P[j, orden[1]],
                          "p_unknown": P[j, clases.index(CLASE_UNKNOWN)],
                          "n_tokens": len(limpiar(textos.iloc[i]).split()), "tokens_conocidos": conocidos,
                          "cobertura": cob, "pliegue": k, "semilla": semilla,
                          "clases_sin_entrenar": ",".join(sorted(set(clases) - set(pipe.classes_)))})
    out = pd.DataFrame(filas)
    out["margen"] = out["p1"] - out["p2"]
    out["acierto"] = out["real"] == out["pred"]
    return out


# ---------------------------------------------------------------- métricas
def metricas(oof: pd.DataFrame, clases: list[str]) -> dict:
    real, pred = oof["real"], oof["pred"]
    p, r, f, s = precision_recall_fscore_support(real, pred, labels=clases, zero_division=0)
    por_clase = pd.DataFrame({"precision": p, "recall": r, "f1": f, "soporte": s}, index=clases)
    iu = clases.index(CLASE_UNKNOWN)
    return {
        "n": int(len(oof)),
        "accuracy": float(accuracy_score(real, pred)),
        "f1_macro": float(f1_score(real, pred, labels=clases, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(real, pred, labels=clases, average="weighted", zero_division=0)),
        "unknown_precision": float(p[iu]), "unknown_recall": float(r[iu]),
        "por_clase": por_clase,
        "matriz": pd.DataFrame(confusion_matrix(real, pred, labels=clases), index=clases, columns=clases),
    }


def por_pliegue(oof: pd.DataFrame, clases: list[str]) -> pd.DataFrame:
    filas = []
    for (sem, k), d in oof.groupby(["semilla", "pliegue"]):
        m = metricas(d, clases)
        filas.append({"semilla": sem, "pliegue": k, "n": m["n"], "grupos_prueba": d["grupo"].nunique(),
                      "accuracy": m["accuracy"], "f1_macro": m["f1_macro"],
                      "unknown_recall": m["unknown_recall"],
                      "clases_sin_entrenar": d["clases_sin_entrenar"].iloc[0] or "—"})
    return pd.DataFrame(filas)


def aplicar_ruteo(oof: pd.DataFrame, cfg: ConfigRuteo) -> np.ndarray:
    """Ruta A (True) / B (False) para cada fila, con las mismas reglas que model.predecir."""
    return np.array([not decidir_ruta(r.pred, r.p1, r.p2, r.p_unknown, r.n_tokens, r.tokens_conocidos,
                                      r.cobertura, cfg) for r in oof.itertuples()])


def resumen_ruteo(oof: pd.DataFrame, auto: np.ndarray) -> dict:
    a = oof[auto]
    fp = a[~a["acierto"]]
    return {"cobertura_a": float(auto.mean()), "n_ruta_a": int(auto.sum()), "n_ruta_b": int((~auto).sum()),
            "exactitud_a": float(a["acierto"].mean()) if len(a) else float("nan"),
            "fp_criticos": int(len(fp)),                                   # Ruta A con clase equivocada
            "fp_fuera_de_dominio": int((fp["real"] == CLASE_UNKNOWN).sum())}  # UNKNOWN archivado como aduanero


def barrido(oofs: list[pd.DataFrame], base: ConfigRuteo = CONFIG_DEFECTO) -> pd.DataFrame:
    """Umbral x margen x regla fuera de dominio; para cada combinación, el resumen en cada repetición."""
    filas = []
    for u in UMBRALES:
        for m in MARGENES:
            for pu in MAX_P_UNKNOWN:
                cfg = replace(base, umbral=u, margen_minimo=m, max_prob_unknown=pu)
                res = [resumen_ruteo(o, aplicar_ruteo(o, cfg)) for o in oofs]
                filas.append({"umbral": u, "margen": m, "max_p_unknown": pu,
                              "cobertura_a_media": np.mean([r["cobertura_a"] for r in res]),
                              "cobertura_a_min": np.min([r["cobertura_a"] for r in res]),
                              "exactitud_a_media": np.nanmean([r["exactitud_a"] for r in res]),
                              "ruta_b_media": np.mean([r["n_ruta_b"] for r in res]),
                              "fp_criticos_total": int(sum(r["fp_criticos"] for r in res)),
                              "fp_criticos_max": int(max(r["fp_criticos"] for r in res)),
                              "fp_ood_total": int(sum(r["fp_fuera_de_dominio"] for r in res))})
    return pd.DataFrame(filas)


def recomendar(tabla: pd.DataFrame) -> dict:
    """Regla: tolerancia de 0 falsos positivos críticos en TODAS las repeticiones; entre esas, la mayor
    cobertura media de Ruta A; empate -> umbral, margen más altos y regla fuera de dominio más estricta
    (lo más conservador). La tolerancia 0 es un supuesto: el negocio debe aprobarla."""
    ok = tabla[tabla["fp_criticos_total"] == 0]
    criterio = "0 FP críticos en las 5 repeticiones"
    if ok.empty:
        ok = tabla[tabla["fp_criticos_total"] == tabla["fp_criticos_total"].min()]
        criterio = "ninguna combinación logra 0 FP críticos; se toma el mínimo"
    mejor = ok.sort_values(["cobertura_a_media", "umbral", "margen", "max_p_unknown"],
                           ascending=[False, False, False, True]).iloc[0]
    return {**mejor.to_dict(), "criterio": criterio, "n_candidatas": int(len(ok))}


def confiabilidad(oof: pd.DataFrame, bins=(0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001)) -> tuple[pd.DataFrame, float]:
    """Tabla de confiabilidad (confianza top-1 por intervalo vs. exactitud observada) y ECE."""
    corte = pd.cut(oof["p1"], bins=list(bins), right=False)
    t = oof.groupby(corte, observed=False).agg(n=("acierto", "size"), confianza_media=("p1", "mean"),
                                                exactitud=("acierto", "mean"))
    t.index = [f"[{iv.left:.1f}, {min(iv.right, 1.0):.1f})" for iv in t.index]
    t["brecha"] = t["confianza_media"] - t["exactitud"]
    ece = float((t["n"] * t["brecha"].abs()).sum() / t["n"].sum())
    return t, ece


# ---------------------------------------------------------------- pruebas adicionales
def dejar_una_familia_fuera(df: pd.DataFrame, cfg: ConfigRuteo = CONFIG_DEFECTO) -> pd.DataFrame:
    """Para cada template_group: entrenar con todos los demás y predecir esa familia completa.
    Es lo más parecido a una 'plantilla nueva de una clase conocida' que permiten los datos."""
    filas = []
    for grupo, d in df.groupby("template_group", sort=False):
        tr = df[df["template_group"] != grupo]
        asegurar_sin_fuga(tr["template_group"], d["template_group"])
        pipe = entrenar(tr)
        res = [predecir(pipe, t, cfg) for t in d[COL_TEXTO]]
        pred = [r["DocumentTypePredicted"] for r in res]
        real = d[COL_CLASE].iloc[0]
        ruta_a = [r["Route"] == "A" for r in res]
        filas.append({"clase": real, "template_group": grupo, "idioma": d["language"].iloc[0],
                      "aciertos": f"{sum(p == real for p in pred)}/{len(d)}",
                      "exactitud": float(np.mean([p == real for p in pred])),
                      "predicciones": ", ".join(f"{c}×{n}" for c, n in pd.Series(pred).value_counts().items()),
                      "p1_media": float(np.mean([r["ProbabilityTop1"] for r in res])),
                      "ruta_a": int(sum(ruta_a)),
                      "ruta_a_erronea": int(sum(a and p != real for a, p in zip(ruta_a, pred)))})
    return pd.DataFrame(filas).sort_values(["clase", "template_group"]).reset_index(drop=True)


def comparar_calibracion(df: pd.DataFrame, semilla: int = 42) -> dict:
    """CalibratedClassifierCV (sigmoid) como comparación OPCIONAL y separada. Solo es válida si dentro de
    cada pliegue de entrenamiento hay una partición interna por grupos donde todas las clases aparecen en
    ambos lados; si no, se reporta NOT_EVALUATED en vez de forzarla."""
    y, g = df[COL_CLASE].to_numpy(), df["template_group"].to_numpy()
    clases = sorted(set(y))
    externo = StratifiedGroupKFold(n_splits=N_PLIEGUES, shuffle=True, random_state=semilla)
    base_P, cal_P, reales, problemas = [], [], [], []
    for k, (tr, te) in enumerate(externo.split(df, y, g)):
        asegurar_sin_fuga(g[tr], g[te])
        interno = list(StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=semilla)
                       .split(np.zeros(len(tr)), y[tr], g[tr]))
        for a, b in interno:
            asegurar_sin_fuga(g[tr][a], g[tr][b])
            if set(y[tr][a]) != set(clases) or set(y[tr][b]) != set(clases):
                problemas.append(f"pliegue {k}: partición interna sin todas las clases en ambos lados")
        if problemas:
            break
        X_tr, X_te = df[COL_TEXTO].iloc[tr], df[COL_TEXTO].iloc[te]
        base_P.append(crear_pipeline().fit(X_tr, y[tr]).predict_proba(X_te))
        cal = CalibratedClassifierCV(crear_pipeline(), method="sigmoid", cv=interno).fit(X_tr, y[tr])
        cal_P.append(cal.predict_proba(X_te))
        reales.append(y[te])
    if problemas:
        return {"estado": "NOT_EVALUATED", "motivo": problemas[0]}
    yr = np.concatenate(reales)
    out = {"estado": "EVALUADO", "metodo": "sigmoid, cv interno = StratifiedGroupKFold(2) por template_group",
           "nota": "Cada calibrador interno ve solo ~1 familia por clase; el resultado es muy inestable."}
    for nombre, Ps in (("sin_calibrar", base_P), ("calibrado", cal_P)):
        P = np.vstack(Ps)
        pred = np.array(clases)[P.argmax(1)]
        oof = pd.DataFrame({"p1": P.max(1), "acierto": pred == yr})
        _, ece = confiabilidad(oof)
        Y = (yr[:, None] == np.array(clases)[None, :]).astype(float)
        out[nombre] = {"accuracy": float((pred == yr).mean()), "ece": ece,
                       "log_loss": float(log_loss(yr, P, labels=clases)),
                       "brier_multiclase": float(((P - Y) ** 2).sum(1).mean()),
                       "p1_media": float(P.max(1).mean())}
    return out


def sensibilidad_C(df: pd.DataFrame, valores=(1, 5, 20, 100)) -> pd.DataFrame:
    """Solo informativo: NO se usa para elegir C (no hay datos para un ajuste anidado honesto)."""
    filas = []
    for C in valores:
        ms = [metricas(predicciones_agrupadas(df, s, C=C), sorted(df[COL_CLASE].unique())) for s in SEMILLAS]
        filas.append({"C": C, "f1_macro_media": np.mean([m["f1_macro"] for m in ms]),
                      "f1_macro_min": np.min([m["f1_macro"] for m in ms]),
                      "unknown_recall_media": np.mean([m["unknown_recall"] for m in ms])})
    return pd.DataFrame(filas)


def holdout_fijo(df: pd.DataFrame, cfg: ConfigRuteo = CONFIG_DEFECTO) -> dict:
    """Modelo base (sin los grupos del holdout fijo) evaluado en el holdout fijo: es el modelo que usa la app."""
    tr, ho = particion_holdout(df)
    asegurar_sin_fuga(tr["template_group"], ho["template_group"])
    return evaluar_en(entrenar(tr), ho, cfg, sorted(df[COL_CLASE].unique()))


def evaluar_en(pipe, ho: pd.DataFrame, cfg: ConfigRuteo, clases: list[str]) -> dict:
    """Métricas de un modelo ya entrenado sobre un conjunto fijo (se usa en la compuerta de reentrenamiento)."""
    res = [predecir(pipe, t, cfg) for t in ho[COL_TEXTO]]
    oof = pd.DataFrame({"real": ho[COL_CLASE].to_numpy(), "pred": [r["DocumentTypePredicted"] for r in res]})
    oof["acierto"] = oof["real"] == oof["pred"]
    m = metricas(oof, clases)
    auto = np.array([r["Route"] == "A" for r in res])
    return {**m, **resumen_ruteo(oof, auto)}


def fp_por_par(oofs: list[pd.DataFrame], cfg: ConfigRuteo) -> pd.DataFrame:
    """Falsos positivos críticos (Ruta A con clase equivocada) agrupados por par real -> predicha."""
    fps = pd.concat([o[aplicar_ruteo(o, cfg) & ~o["acierto"]] for o in oofs])
    if fps.empty:
        return pd.DataFrame(columns=["real", "pred", "n", "grupos", "p1_media"])
    return (fps.groupby(["real", "pred"]).agg(n=("p1", "size"), grupos=("grupo", lambda s: ", ".join(sorted(set(s)))),
                                              p1_media=("p1", "mean")).reset_index().sort_values("n", ascending=False))


def por_idioma(oofs: list[pd.DataFrame]) -> pd.DataFrame:
    o = pd.concat(oofs)
    return o.groupby("idioma").agg(n_predicciones=("acierto", "size"), exactitud=("acierto", "mean"),
                                   p1_media=("p1", "mean")).reset_index()


def split_aleatorio(df: pd.DataFrame, semilla: int = 42) -> dict:
    """CONTRASTE, no métrica válida: StratifiedKFold sin grupos deja variaciones de la misma plantilla en
    entrenamiento y prueba. La diferencia con la evaluación agrupada mide cuánto infla la fuga de plantilla."""
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    y = df[COL_CLASE].to_numpy()
    pred = cross_val_predict(crear_pipeline(), df[COL_TEXTO], y,
                             cv=StratifiedKFold(N_PLIEGUES, shuffle=True, random_state=semilla))
    return {"accuracy": float(accuracy_score(y, pred)),
            "f1_macro": float(f1_score(y, pred, average="macro"))}


def tiempo_prediccion(pipe, textos, cfg: ConfigRuteo = CONFIG_DEFECTO) -> float:
    """Milisegundos promedio por documento de model.predecir (incluye reglas de ruteo)."""
    t0 = time.perf_counter()
    for t in textos:
        predecir(pipe, t, cfg)
    return 1000 * (time.perf_counter() - t0) / len(textos)
