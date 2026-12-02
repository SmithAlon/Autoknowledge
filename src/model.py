"""Entrenamiento, predicción con ruteo A/B y recomendación (TF-IDF + Regresión Logística).

El algoritmo es el mismo del prototipo de oficina: normalización (src/nlp.py) -> TF-IDF -> Regresión
Logística -> probabilidad -> reglas de ruteo. Cambian los datos (documentos aduaneros), la salida
(top-1, top-2, margen, motivos) y las reglas de Ruta A, que ahora exigen TODAS las condiciones.
La evaluación agrupada está en src/evaluacion_aduanas.py.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline

from .datos_aduanas import CLASE_UNKNOWN
from .nlp import limpiar, normalizar, palabras_por_raiz
from .versiones import hash_json

COL_ID, COL_TEXTO, COL_CLASE = "record_id", "extracted_text", "final_category"

# Hiperparámetros del prototipo original. Se mantienen: la sensibilidad a C se reporta en
# docs/metricas_aduanas.md pero NO se usó para elegir (no hay datos suficientes para un ajuste anidado honesto).
PARAMS_TFIDF = {"ngram_range": (1, 1), "sublinear_tf": True}
PARAMS_LR = {"C": 20, "max_iter": 2000}


@dataclass(frozen=True)
class ConfigRuteo:
    """Todos los parámetros de la decisión Ruta A / Ruta B en un solo lugar.

    Los valores por defecto salen del barrido de docs/metricas_aduanas.md (generar_metricas.py).
    La versión se deriva del contenido: si cambia cualquier valor, cambia ThresholdVersion."""
    umbral: float = 0.80                 # probabilidad top-1 mínima
    margen_minimo: float = 0.30          # top-1 menos top-2 mínimo
    min_tokens: int = 8                  # tokens tras limpiar() (sin stopwords ni tokens de 1-2 letras)
    min_tokens_conocidos: int = 5        # tokens presentes en el vocabulario ajustado
    min_cobertura_vocab: float = 0.50    # fracción de tokens normalizados presentes en el vocabulario
    max_prob_unknown: float = 0.10       # regla fuera de dominio: P(UNKNOWN) >= esto bloquea la Ruta A

    @property
    def version(self) -> str:
        return "umbral-" + hash_json(asdict(self))

    def como_dict(self) -> dict:
        return {**asdict(self), "version": self.version}


CONFIG_DEFECTO = ConfigRuteo()

# Códigos de motivo de Ruta B (se guardan en la base y se muestran al revisor)
MOTIVOS = {
    "TEXTO_VACIO": "El documento no tiene texto legible.",
    "TEXTO_DEMASIADO_CORTO": "El texto es demasiado corto para clasificarlo con confianza.",
    "SIN_VOCABULARIO_CONOCIDO": "Pocas palabras del documento existen en el vocabulario del modelo.",
    "PROBABILIDAD_BAJA": "La probabilidad de la clase sugerida está por debajo del umbral.",
    "MARGEN_BAJO": "Las dos clases más probables están demasiado cerca.",
    "SENAL_FUERA_DE_DOMINIO": "El modelo asigna probabilidad relevante a UNKNOWN_OR_OUT_OF_DOMAIN.",
    "CLASE_UNKNOWN_PREDICHA": "El documento parece no pertenecer al catálogo: nunca se archiva solo.",
}


def crear_pipeline(C: float | None = None) -> Pipeline:
    lr = {**PARAMS_LR, **({"C": C} if C is not None else {})}
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=normalizar, **PARAMS_TFIDF)),
        ("clf", LogisticRegression(**lr)),
    ])


def entrenar(df: pd.DataFrame, C: float | None = None) -> Pipeline:
    pipe = crear_pipeline(C)
    pipe.fit(df[COL_TEXTO], df[COL_CLASE])
    return pipe


def cobertura_vocabulario(pipe: Pipeline, texto: str) -> tuple[int, int, float]:
    """(tokens normalizados, tokens en el vocabulario ajustado, fracción). Usa el mismo analizador del TF-IDF."""
    tfidf = pipe.named_steps["tfidf"]
    tokens = tfidf.build_analyzer()(texto)
    conocidos = sum(t in tfidf.vocabulary_ for t in tokens)
    return len(tokens), conocidos, (conocidos / len(tokens) if tokens else 0.0)


def decidir_ruta(top1: str, p1: float, p2: float, p_unknown: float, n_tokens: int, n_conocidos: int,
                 cobertura: float, cfg: ConfigRuteo = CONFIG_DEFECTO) -> list[str]:
    """Devuelve la lista de motivos de Ruta B. Lista vacía = Ruta A (todas las condiciones pasan).
    Función pura para poder probar cada condición por separado."""
    motivos = []
    if n_tokens == 0:
        motivos.append("TEXTO_VACIO")
    elif n_tokens < cfg.min_tokens:
        motivos.append("TEXTO_DEMASIADO_CORTO")
    if n_tokens and (n_conocidos < cfg.min_tokens_conocidos or cobertura < cfg.min_cobertura_vocab):
        motivos.append("SIN_VOCABULARIO_CONOCIDO")
    if p1 < cfg.umbral:
        motivos.append("PROBABILIDAD_BAJA")
    if p1 - p2 < cfg.margen_minimo:
        motivos.append("MARGEN_BAJO")
    if top1 == CLASE_UNKNOWN:
        motivos.append("CLASE_UNKNOWN_PREDICHA")
    elif p_unknown >= cfg.max_prob_unknown:
        motivos.append("SENAL_FUERA_DE_DOMINIO")
    return motivos


def predecir(pipe: Pipeline, texto: str, cfg: ConfigRuteo = CONFIG_DEFECTO) -> dict:
    """Predicción con los campos de auditoría del roadmap y los motivos de revisión."""
    texto = texto or ""
    proba = pipe.predict_proba([texto])[0]
    clases = [str(c) for c in pipe.classes_]
    orden = np.argsort(proba)[::-1]
    top1, top2 = clases[orden[0]], clases[orden[1]]
    p1, p2 = float(proba[orden[0]]), float(proba[orden[1]])
    p_unk = float(proba[clases.index(CLASE_UNKNOWN)]) if CLASE_UNKNOWN in clases else 0.0
    n_tok = len(limpiar(texto).split())
    _, n_conocidos, cobertura = cobertura_vocabulario(pipe, texto)
    motivos = decidir_ruta(top1, p1, p2, p_unk, n_tok, n_conocidos, cobertura, cfg)
    ruta = "B" if motivos else "A"
    return {
        "DocumentTypePredicted": top1,
        "Top2Class": top2,
        "ProbabilityTop1": p1,
        "ProbabilityTop2": p2,
        "ProbabilityMargin": p1 - p2,
        "ThresholdUsed": cfg.umbral,
        "MarginUsed": cfg.margen_minimo,
        "ThresholdVersion": cfg.version,
        "Route": ruta,
        "RouteReasons": motivos,
        "automatico": ruta == "A",
        "probabilidad_unknown": p_unk,
        "tokens": n_tok,
        "tokens_conocidos": n_conocidos,
        "cobertura_vocabulario": cobertura,
        "probabilidades": {clases[i]: float(proba[i]) for i in orden},
    }


def similares(pipe: Pipeline, df: pd.DataFrame, texto: str, k: int = 3) -> pd.DataFrame:
    """Documentos más parecidos por similitud coseno sobre TF-IDF. Solo evidencia de apoyo:
    no interviene en la clase ni en la ruta."""
    tfidf = pipe.named_steps["tfidf"]
    sims = cosine_similarity(tfidf.transform([texto]), tfidf.transform(df[COL_TEXTO]))[0]
    top = np.argsort(sims)[::-1][:k]
    out = df.iloc[top][[COL_ID, COL_TEXTO, COL_CLASE]].copy()
    out["similitud"] = sims[top]
    q = set(palabras_por_raiz(texto))
    out["terminos_compartidos"] = [", ".join(sorted(w for r_, w in palabras_por_raiz(t).items() if r_ in q))
                                   for t in out[COL_TEXTO]]
    return out.reset_index(drop=True)


def terminos_clave(pipe: Pipeline, texto: str, n: int = 5, frec_doc: np.ndarray | None = None,
                   min_df: int = 1) -> list[str]:
    """Palabras del documento con mayor peso TF-IDF, devueltas como palabra original (no como raíz).
    Con frec_doc se descartan términos presentes en menos de min_df documentos del repositorio."""
    tfidf = pipe.named_steps["tfidf"]
    vec = tfidf.transform([texto])
    nombres = np.array(tfidf.get_feature_names_out())
    legible = palabras_por_raiz(texto)
    out = []
    for i in vec.toarray()[0].argsort()[::-1]:
        if vec[0, i] <= 0:
            break
        if frec_doc is not None and frec_doc[i] < min_df:
            continue
        out.append(legible.get(nombres[i], nombres[i]))
        if len(out) == n:
            break
    return out
