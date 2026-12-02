"""Entrenamiento, evaluación, predicción y recomendación (TF-IDF + Regresión Logística)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.metrics.pairwise import cosine_similarity

from .nlp import normalizar, palabras_por_raiz, raiz

RAIZ = Path(__file__).resolve().parent.parent
DATASET = RAIZ / "data" / "legacy" / "reportes_etiquetados.csv"  # temporal: se reemplaza por customs_v1
UMBRAL_DEFECTO = 0.70  # calibrado con validación cruzada (ver docs/); el 80 % de la Parte 1 se puede probar en la app


def crear_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=normalizar, ngram_range=(1, 1), sublinear_tf=True)),
        ("clf", LogisticRegression(C=20, max_iter=2000)),
    ])


def cargar_dataset(ruta: Path = DATASET) -> pd.DataFrame:
    return pd.read_csv(ruta)


def entrenar(df: pd.DataFrame) -> Pipeline:
    pipe = crear_pipeline()
    pipe.fit(df["texto"], df["categoria"])
    return pipe


@dataclass
class Evaluacion:
    accuracy: float
    reporte: pd.DataFrame      # precision, recall, f1, soporte por clase + promedios
    matriz: pd.DataFrame       # matriz de confusión (filas = real, columnas = predicho)
    probas: np.ndarray         # probabilidad máxima de cada reporte (validación cruzada)
    aciertos: np.ndarray       # bool: la predicción fue correcta


def evaluar(df: pd.DataFrame, k: int = 5, semilla: int = 42) -> Evaluacion:
    """Validación cruzada estratificada: cada reporte se predice sin haber sido visto en el entrenamiento."""
    pipe = crear_pipeline()
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=semilla)
    probas = cross_val_predict(pipe, df["texto"], df["categoria"], cv=cv, method="predict_proba")
    clases = sorted(df["categoria"].unique())
    pred = np.array(clases)[probas.argmax(axis=1)]
    real = df["categoria"].to_numpy()
    p, r, f, s = precision_recall_fscore_support(real, pred, labels=clases, zero_division=0)
    rep = pd.DataFrame({"precision": p, "recall": r, "f1": f, "soporte": s}, index=clases)
    macro = precision_recall_fscore_support(real, pred, average="macro", zero_division=0)[:3]
    rep.loc["promedio macro"] = [*macro, int(s.sum())]
    mat = pd.DataFrame(confusion_matrix(real, pred, labels=clases), index=clases, columns=clases)
    return Evaluacion(accuracy_score(real, pred), rep, mat, probas.max(axis=1), pred == real)


def predecir(pipe: Pipeline, texto: str, umbral: float = UMBRAL_DEFECTO) -> dict:
    proba = pipe.predict_proba([texto])[0]
    orden = np.argsort(proba)[::-1]
    clases = pipe.classes_
    conf = float(proba[orden[0]])
    return {
        "categoria": str(clases[orden[0]]),
        "confianza": conf,
        "ruta": "A (archivo automático)" if conf >= umbral else "B (revisión humana)",
        "automatico": conf >= umbral,
        "probabilidades": {str(clases[i]): float(proba[i]) for i in orden},
    }


def similares(pipe: Pipeline, df: pd.DataFrame, texto: str, k: int = 3) -> pd.DataFrame:
    """Reportes más parecidos por similitud coseno sobre los vectores TF-IDF."""
    tfidf = pipe.named_steps["tfidf"]
    sims = cosine_similarity(tfidf.transform([texto]), tfidf.transform(df["texto"]))[0]
    top = np.argsort(sims)[::-1][:k]
    out = df.iloc[top][["id", "texto", "categoria"]].copy()
    out["similitud"] = sims[top]
    # términos compartidos: la evidencia de por qué se consideran parecidos
    q = set(palabras_por_raiz(texto))
    out["terminos_compartidos"] = [", ".join(sorted(w for r_, w in palabras_por_raiz(t).items() if r_ in q))
                                   for t in out["texto"]]
    return out.reset_index(drop=True)


def terminos_clave(pipe: Pipeline, texto: str, n: int = 5, frec_doc: np.ndarray | None = None,
                   min_df: int = 1) -> list[str]:
    """Palabras del reporte con mayor peso TF-IDF, devueltas como palabra original (no como raíz).
    Si se pasa frec_doc (reportes del repositorio donde aparece cada término), se descartan los
    términos que aparecen en menos de min_df reportes: así los términos conectan reportes distintos."""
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
