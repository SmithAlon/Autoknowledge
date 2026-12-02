"""Identificadores de versión DERIVADOS (hash de contenido), nunca escritos a mano.

Cada predicción guarda estas versiones para que cualquier resultado automático pueda rastrearse
hasta el dataset, el catálogo, el preprocesamiento, el vectorizador, el modelo y el umbral usados.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
LARGO = 10  # caracteres del hash que se muestran


def hash_bytes(*partes: bytes) -> str:
    h = hashlib.sha256()
    for p in partes:
        h.update(hashlib.sha256(p).digest())  # hash de hashes: el orden y los límites importan
    return h.hexdigest()[:LARGO]


def hash_json(obj) -> str:
    return hash_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))


def version_archivos(rutas: list[Path], prefijo: str) -> str:
    """Hash del contenido de varios archivos, en orden de nombre (independiente de la ruta absoluta)."""
    rutas = sorted(rutas, key=lambda p: p.name)
    return f"{prefijo}-" + hash_bytes(*(p.name.encode() + b"\0" + p.read_bytes() for p in rutas))


def version_preprocesamiento() -> str:
    """Cambia si cambia el código de normalización (src/nlp.py)."""
    return version_archivos([RAIZ / "src" / "nlp.py"], "prep")
