"""Repositorio centralizado en SQLite: reportes archivados y bitácora de correcciones."""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
RUTA_DB = RAIZ / "data" / "autoknowledge.db"

ESQUEMA = """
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
"""


def _ahora() -> str:
    return datetime.now().isoformat(timespec="seconds")


def conectar(ruta: Path = RUTA_DB) -> sqlite3.Connection:
    con = sqlite3.connect(ruta, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.executescript(ESQUEMA)
    return con


def inicializar(con: sqlite3.Connection, df_historico: pd.DataFrame) -> None:
    """Carga el dataset etiquetado como reportes históricos validados (solo la primera vez)."""
    if con.execute("SELECT COUNT(*) FROM reportes").fetchone()[0] == 0:
        con.executemany(
            "INSERT INTO reportes VALUES (?,?,?,?,?,?,?)",
            [(r.id, r.texto, r.categoria, None, "validado", "historico", _ahora()) for r in df_historico.itertuples()],
        )
        con.commit()


def siguiente_id(con: sqlite3.Connection) -> str:
    n = con.execute("SELECT COUNT(*) FROM reportes").fetchone()[0]
    return f"REP-{n + 1:03d}"


def archivar(con, texto: str, categoria: str, confianza: float, automatico: bool) -> str:
    """Track A -> estado 'automatico'. Track B -> estado 'pendiente' hasta que un empleado lo valide."""
    rid = siguiente_id(con)
    con.execute("INSERT INTO reportes VALUES (?,?,?,?,?,?,?)",
                (rid, texto, categoria, confianza, "automatico" if automatico else "pendiente", "nuevo", _ahora()))
    con.commit()
    return rid


def validar(con, reporte_id: str, categoria_final: str) -> bool:
    """El empleado confirma o corrige. La decisión humana prevalece sobre la del modelo.
    Devuelve True si fue una corrección (cambió la categoría)."""
    fila = con.execute("SELECT categoria, confianza FROM reportes WHERE id=?", (reporte_id,)).fetchone()
    corrigio = fila["categoria"] != categoria_final
    if corrigio:
        con.execute("INSERT INTO correcciones (reporte_id, categoria_predicha, categoria_final, confianza, fecha) VALUES (?,?,?,?,?)",
                    (reporte_id, fila["categoria"], categoria_final, fila["confianza"], _ahora()))
    con.execute("UPDATE reportes SET categoria=?, estado='validado' WHERE id=?", (categoria_final, reporte_id))
    con.commit()
    return corrigio


def reportes(con, estado: str | None = None) -> pd.DataFrame:
    q = "SELECT * FROM reportes" + (" WHERE estado=?" if estado else "") + " ORDER BY id"
    return pd.read_sql_query(q, con, params=(estado,) if estado else ())


def correcciones(con) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM correcciones ORDER BY id DESC", con)


def datos_entrenamiento(con) -> pd.DataFrame:
    """Histórico + reportes nuevos validados por una persona (incluye las correcciones)."""
    return pd.read_sql_query("SELECT id, texto, categoria FROM reportes WHERE estado='validado' ORDER BY id", con)
