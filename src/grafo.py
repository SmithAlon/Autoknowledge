"""Grafo de conocimiento navegable (pyvis): Documento, Tipo de documento y Término clave."""
from __future__ import annotations

import html as _html

import numpy as np
import pandas as pd
from pyvis.network import Network
from sklearn.metrics.pairwise import cosine_similarity

from .model import COL_CLASE, COL_ID, COL_TEXTO, terminos_clave

COLORES = {"PEDIMENTO": "#6a1b9a", "COMMERCIAL_INVOICE": "#2e7d32", "PACKING_LIST": "#ef6c00",
           "BILL_OF_LADING_OR_WAYBILL": "#1565c0", "CARTA_PORTE": "#00838f", "UNKNOWN_OR_OUT_OF_DOMAIN": "#616161"}
COLOR_OTRO = "#6d4c41"


def _t(s) -> str:
    """Escapa texto de reportes antes de incrustarlo en el HTML del grafo."""
    return _html.escape(str(s))


def _color(cat: str) -> str:
    return COLORES.get(cat, COLOR_OTRO)


def construir(df: pd.DataFrame, pipe, categoria: str | None = None, foco: str | None = None,
              nuevo: dict | None = None, max_reportes: int = 25, umbral_similitud: float = 0.20,
              terminos_por_reporte: int = 3) -> tuple[str, dict]:
    """Devuelve (html, resumen). Vistas:
    - categoria: reportes de esa categoría (hasta max_reportes) con sus términos clave.
    - foco: un reporte (id) con su vecindad: categoría, términos y reportes similares.
    - nuevo: {'texto','categoria','confianza'} un reporte recién clasificado y sus conexiones.
    """
    tfidf = pipe.named_steps["tfidf"]
    X = tfidf.transform(df[COL_TEXTO])
    sims = cosine_similarity(X)
    frec = np.asarray((X > 0).sum(axis=0)).ravel()  # en cuántos reportes aparece cada término
    nombres = list(tfidf.get_feature_names_out())
    idx = {rid: i for i, rid in enumerate(df[COL_ID])}

    def _terminos(texto, n):
        # solo términos presentes en >= 2 reportes: así conectan reportes distintos
        return terminos_clave(pipe, texto, n, frec_doc=frec, min_df=2)

    if foco and foco in idx:
        i = idx[foco]
        vecinos = [j for j in np.argsort(sims[i])[::-1] if j != i and sims[i, j] >= 0.08][:6]
        sel = [i] + vecinos
    elif categoria:
        sel = list(df.index[df[COL_CLASE] == categoria][:max_reportes])
    elif nuevo:
        sel = []  # solo el reporte nuevo y sus 3 vecinos más parecidos
    else:
        sel = list(df.groupby(COL_CLASE, group_keys=False).head(max_reportes // 6 + 1).index)

    net = Network(height="560px", width="100%", directed=False, bgcolor="#ffffff", cdn_resources="remote")
    net.barnes_hut(gravity=-6000, spring_length=120)
    nodos = {"Reporte": 0, "Categoría": 0, "Término clave": 0}
    relaciones = {"pertenece a": 0, "contiene": 0, "es similar a": 0}

    def nodo(id_, **kw):
        if id_ not in net.get_nodes():
            net.add_node(id_, **kw)
            return True
        return False

    for j in sel:
        fila = df.iloc[j]
        cat = fila[COL_CLASE]
        if nodo(f"cat:{cat}", label=_t(cat), shape="box", color=_color(cat), size=32,
                font={"color": "#ffffff", "size": 18}, title=f"Categoría: {cat}"):
            nodos["Categoría"] += 1
        resaltado = foco == fila[COL_ID]
        if nodo(fila[COL_ID], label=fila[COL_ID], shape="dot", size=22 if resaltado else 14, color=_color(cat),
                borderWidth=4 if resaltado else 1, title=_t(f"{fila[COL_ID]}: {fila[COL_TEXTO]}")):
            nodos["Reporte"] += 1
        net.add_edge(fila[COL_ID], f"cat:{cat}", label="pertenece a", color="#9e9e9e")
        relaciones["pertenece a"] += 1
        for t in _terminos(fila[COL_TEXTO], terminos_por_reporte):
            if nodo(f"t:{t}", label=t, shape="ellipse", color="#ffb300", size=10, title="Término clave"):
                nodos["Término clave"] += 1
            net.add_edge(fila[COL_ID], f"t:{t}", label="contiene", color="#ffe082", dashes=True)
            relaciones["contiene"] += 1

    # relaciones de similitud entre los reportes visibles (evidencia de la recomendación)
    for a in range(len(sel)):
        for b in range(a + 1, len(sel)):
            s = sims[sel[a], sel[b]]
            if s >= umbral_similitud + 0.05 or (foco and sel[a] == idx.get(foco) and s >= 0.08):
                net.add_edge(df.iloc[sel[a]][COL_ID], df.iloc[sel[b]][COL_ID], label=f"{s:.2f}", color="#455a64",
                             width=1 + 3 * float(s), title=f"Similitud coseno: {s:.2f}")
                relaciones["es similar a"] += 1

    if nuevo:
        cat = nuevo["categoria"]
        if nodo(f"cat:{cat}", label=_t(cat), shape="box", color=_color(cat), size=32,
                font={"color": "#ffffff", "size": 18}):
            nodos["Categoría"] += 1
        nodo("NUEVO", label="NUEVO", shape="star", size=30, color="#ff1744",
             title=_t(f"{nuevo['texto']} (confianza {nuevo['confianza']:.0%})"))
        nodos["Reporte"] += 1
        net.add_edge("NUEVO", f"cat:{cat}", label=f"sugerida {nuevo['confianza']:.0%}", color="#ff1744", width=3)
        relaciones["pertenece a"] += 1
        for t in _terminos(nuevo["texto"], terminos_por_reporte):
            if nodo(f"t:{t}", label=t, shape="ellipse", color="#ffb300", size=10, title="Término clave"):
                nodos["Término clave"] += 1
            net.add_edge("NUEVO", f"t:{t}", label="contiene", color="#ffe082", dashes=True)
            relaciones["contiene"] += 1
        qs = cosine_similarity(tfidf.transform([nuevo["texto"]]), X)[0]
        for j in np.argsort(qs)[::-1][:3]:
            if qs[j] > 0:
                if nodo(df.iloc[j][COL_ID], label=df.iloc[j][COL_ID], shape="dot", size=14, color=_color(df.iloc[j][COL_CLASE]),
                        title=_t(df.iloc[j][COL_TEXTO])):
                    nodos["Reporte"] += 1
                net.add_edge("NUEVO", df.iloc[j][COL_ID], label=f"{qs[j]:.2f}", color="#455a64", width=1 + 3 * float(qs[j]))
                relaciones["es similar a"] += 1

    net.set_options('{"interaction":{"hover":true,"navigationButtons":true},"edges":{"font":{"size":9}}}')
    return net.generate_html(notebook=False), {"nodos": nodos, "relaciones": relaciones}
