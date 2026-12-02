"""Registro de versiones de modelo en disco (models/<ModelVersion>/) con un puntero al modelo activo.

Cada reentrenamiento crea una versión NUEVA; nunca se sobrescribe una existente. Activar es un paso
explícito y las versiones anteriores quedan en disco para poder volver atrás (rollback).
Los .joblib son pickles: cargar solo modelos generados por esta misma aplicación.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from .model import PARAMS_LR, PARAMS_TFIDF
from .versiones import hash_bytes, hash_json

RAIZ = Path(__file__).resolve().parent.parent
DIR_MODELOS = RAIZ / "models"
ARCHIVO_ACTIVO = "ACTIVO.json"


def version_vectorizador(pipe: Pipeline) -> str:
    tfidf = pipe.named_steps["tfidf"]
    return "tfidf-" + hash_json({"params": str(PARAMS_TFIDF), "vocabulario": sorted(tfidf.vocabulary_.items()),
                                 "idf": [round(float(x), 10) for x in tfidf.idf_]})


def version_modelo(pipe: Pipeline) -> str:
    """Derivada del contenido (coeficientes + clases + vectorizador): el mismo entrenamiento da la misma versión."""
    clf = pipe.named_steps["clf"]
    return "modelo-" + hash_bytes(clf.coef_.round(10).tobytes(), clf.intercept_.round(10).tobytes(),
                                  "|".join(map(str, clf.classes_)).encode(), str(PARAMS_LR).encode(),
                                  version_vectorizador(pipe).encode())


def guardar(pipe: Pipeline, metadatos: dict, directorio: Path = DIR_MODELOS) -> dict:
    """Guarda una versión nueva. Si ya existe la misma versión (mismo contenido), la reutiliza sin sobrescribir."""
    version = version_modelo(pipe)
    destino = Path(directorio) / version
    manifiesto = {"ModelVersion": version, "VectorizerVersion": version_vectorizador(pipe),
                  "creado_en": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "clases": [str(c) for c in pipe.classes_], **metadatos}
    if (destino / "manifiesto.json").exists():
        return json.loads((destino / "manifiesto.json").read_text(encoding="utf-8"))
    destino.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, destino / "modelo.joblib")
    (destino / "manifiesto.json").write_text(json.dumps(manifiesto, ensure_ascii=False, indent=1, default=str),
                                             encoding="utf-8")
    return manifiesto


def actualizar_manifiesto(version: str, cambios: dict, directorio: Path = DIR_MODELOS) -> dict:
    ruta = Path(directorio) / version / "manifiesto.json"
    m = json.loads(ruta.read_text(encoding="utf-8"))
    m.update(cambios)
    ruta.write_text(json.dumps(m, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return m


def cargar(version: str, directorio: Path = DIR_MODELOS) -> tuple[Pipeline, dict]:
    destino = Path(directorio) / version
    return joblib.load(destino / "modelo.joblib"), json.loads((destino / "manifiesto.json").read_text(encoding="utf-8"))


def version_activa(directorio: Path = DIR_MODELOS) -> str | None:
    ruta = Path(directorio) / ARCHIVO_ACTIVO
    return json.loads(ruta.read_text(encoding="utf-8"))["ModelVersion"] if ruta.exists() else None


def activar(version: str, activado_por: str, directorio: Path = DIR_MODELOS) -> None:
    directorio = Path(directorio)
    if not (directorio / version / "modelo.joblib").exists():
        raise FileNotFoundError(f"No existe la versión {version}")
    registro = {"ModelVersion": version, "anterior": version_activa(directorio), "activado_por": activado_por,
                "activado_en": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    tmp = directorio / (ARCHIVO_ACTIVO + ".tmp")
    tmp.write_text(json.dumps(registro, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(directorio / ARCHIVO_ACTIVO)  # reemplazo atómico
    with (directorio / "historial_activaciones.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")


def versiones_activadas(directorio: Path = DIR_MODELOS) -> list[str]:
    ruta = Path(directorio) / "historial_activaciones.jsonl"
    if not ruta.exists():
        return []
    return [json.loads(l)["ModelVersion"] for l in ruta.read_text(encoding="utf-8").splitlines() if l.strip()]


def revertir_a(version: str, activado_por: str, directorio: Path = DIR_MODELOS) -> None:
    """Rollback: solo a una versión que ya estuvo activa (ya pasó su compuerta en su momento)."""
    if version not in versiones_activadas(directorio):
        raise ValueError(f"{version} nunca estuvo activa; usa la compuerta para activarla.")
    activar(version, f"{activado_por} (rollback)", directorio)


def listar(directorio: Path = DIR_MODELOS) -> list[dict]:
    directorio = Path(directorio)
    if not directorio.exists():
        return []
    ms = [json.loads(p.read_text(encoding="utf-8")) for p in directorio.glob("*/manifiesto.json")]
    return sorted(ms, key=lambda m: m["creado_en"], reverse=True)
