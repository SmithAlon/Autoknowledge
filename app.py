"""AutoKnowledge – clasificación de documentos aduaneros y logísticos (Fase 1, Streamlit).

Solo indica QUÉ TIPO de documento es. No valida contenido, no clasifica fracciones arancelarias,
no autoriza despachos y no emite conclusiones legales.
"""
import json
import os
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

from src import db, grafo
from src import registro_modelos as reg
from src import reentrenamiento as rt
from src.datos_aduanas import CLASE_UNKNOWN, cargar_catalogo, cargar_dataset_aduanas
from src.model import (COL_CLASE, COL_ID, COL_TEXTO, CONFIG_DEFECTO, MOTIVOS, predecir, similares,
                       terminos_clave)
from src.versiones import version_preprocesamiento

RAIZ = Path(__file__).resolve().parent
DIR_MODELOS = Path(os.environ.get("AUTOKNOWLEDGE_MODELOS", reg.DIR_MODELOS))
RUTA_DB = Path(os.environ.get("AUTOKNOWLEDGE_DB", db.RUTA_DB))
RUTA_METRICAS = RAIZ / "docs" / "metricas_aduanas.json"
BANNER = "Dataset sintético, métricas no representan desempeño en producción."
MAX_BYTES = 1_000_000

st.set_page_config(page_title="AutoKnowledge Aduanas", page_icon="🛃", layout="wide")


# ---------- estado ----------
@st.cache_resource
def _conexion(ruta: str):
    return db.conectar(Path(ruta))


@st.cache_data
def _datos():
    return cargar_dataset_aduanas(), cargar_catalogo()


@st.cache_resource
def _modelo(version: str, directorio: str):
    return reg.cargar(version, Path(directorio))


con = _conexion(str(RUTA_DB))
df, catalogo = _datos()
clases = catalogo.activas
version_activa = rt.asegurar_modelo_base(df, catalogo, CONFIG_DEFECTO, DIR_MODELOS)
pipe, manifiesto = _modelo(version_activa, str(DIR_MODELOS))
st.session_state.setdefault("ultimo", None)

# ---------- barra lateral ----------
st.sidebar.title("🛃 AutoKnowledge Aduanas")
st.sidebar.caption("Fase 1 · clasificación del tipo de documento")
st.sidebar.warning(BANNER)
revisor = st.sidebar.text_input("Tu nombre (para la bitácora de revisión)", key="revisor")
with st.sidebar.expander("Reglas de ruteo", expanded=False):
    umbral = st.slider("Umbral de probabilidad top-1", 0.40, 0.95, CONFIG_DEFECTO.umbral, 0.05,
                       help="Valor recomendado por el barrido de docs/metricas_aduanas.md. Cambiarlo crea otra ThresholdVersion.")
    margen = st.slider("Margen mínimo top-1 − top-2", 0.0, 0.5, CONFIG_DEFECTO.margen_minimo, 0.05)
    cfg = replace(CONFIG_DEFECTO, umbral=umbral, margen_minimo=margen)
    st.caption(f"Mín. tokens {cfg.min_tokens} · mín. tokens conocidos {cfg.min_tokens_conocidos} · "
               f"cobertura de vocabulario ≥ {cfg.min_cobertura_vocab:.0%} · P(UNKNOWN) < {cfg.max_prob_unknown:.0%}")
    if cfg != CONFIG_DEFECTO:
        st.warning("Estás usando valores distintos a los recomendados.")
preds = db.predicciones(con)
st.sidebar.metric("Documentos clasificados", len(preds))
st.sidebar.metric("Pendientes de revisión", int((preds["ValidationStatus"] == "PENDIENTE").sum()))
versiones = {"ModelVersion": version_activa, "VectorizerVersion": manifiesto["VectorizerVersion"],
             "DatasetVersion": manifiesto["DatasetVersion"], "LabelCatalogVersion": catalogo.version,
             "PreprocessingVersion": version_preprocesamiento(), "ThresholdVersion": cfg.version}
with st.sidebar.expander("Versiones en uso"):
    st.json(versiones)
    if manifiesto["LabelCatalogVersion"] != catalogo.version or manifiesto["PreprocessingVersion"] != version_preprocesamiento():
        st.error("El modelo activo se entrenó con otro catálogo o preprocesamiento. Reentrena antes de usarlo.")

st.warning(f"⚠️ {BANNER}")
tab_clas, tab_pend, tab_repo, tab_grafo, tab_met = st.tabs(
    ["📝 Clasificar", "📥 Bandeja de revisión", "🔎 Repositorio", "🕸️ Grafo", "📊 Métricas y modelos"])


def _mostrar_motivos(motivos: list[str]) -> None:
    for m in motivos:
        st.markdown(f"- **{m}**: {MOTIVOS.get(m, m)}")


def _formulario_revision(doc_id: str, sugerida: str, clave: str) -> None:
    """Acciones del revisor: confirmar, elegir otra categoría, marcar UNKNOWN, candidato a nueva categoría."""
    acciones = {"Confirmar la sugerencia": "CONFIRMAR", "Elegir otra categoría aprobada": "CORREGIR",
                f"Marcar {CLASE_UNKNOWN}": "ASIGNAR_UNKNOWN", "Proponer nueva categoría": "CANDIDATO_NUEVA_CATEGORIA"}
    with st.form(f"rev_{clave}"):
        etiqueta = st.radio("Decisión", list(acciones), key=f"acc_{clave}", horizontal=True)
        otra = st.selectbox("Categoría (si eliges otra)", [c for c in clases if c != sugerida], key=f"cat_{clave}")
        candidata = st.text_input("Nombre propuesto (si propones nueva categoría)", key=f"cand_{clave}")
        motivo = st.selectbox("Motivo", list(db.MOTIVOS_REVISION), format_func=lambda k: f"{k} — {db.MOTIVOS_REVISION[k]}",
                              key=f"mot_{clave}")
        notas = st.text_area("Justificación", key=f"not_{clave}", height=68)
        if st.form_submit_button("Guardar decisión"):
            accion = acciones[etiqueta]
            try:
                db.revisar(con, doc_id, revisor, accion, otra if accion == "CORREGIR" else None, motivo, clases,
                           notas, candidata)
            except db.ErrorRevision as e:
                st.error(str(e))
            else:
                st.toast(f"{doc_id}: decisión registrada")
                st.rerun()


# ---------- 1. Clasificar ----------
with tab_clas:
    st.subheader("Clasificar un documento (.txt)")
    st.caption("Sube un archivo .txt o pega el texto extraído. Esta versión no hace OCR ni lee PDF.")
    ejemplos = {"—": ""} | {f"{r[COL_ID]} ({r[COL_CLASE]})": r[COL_TEXTO]
                            for _, r in df.groupby(COL_CLASE).head(1).iterrows()}
    c1, c2 = st.columns([3, 1])
    with c2:
        ej = st.selectbox("Cargar un ejemplo del dataset", list(ejemplos))
        archivo = st.file_uploader("Archivo .txt", type=["txt"])
    with c1:
        texto = st.text_area("Texto del documento", value=ejemplos[ej], height=220,
                             placeholder="Pega aquí el texto extraído del documento…")
    nombre = None
    if archivo is not None:
        datos = archivo.getvalue()
        if len(datos) > MAX_BYTES:
            st.error("El archivo supera 1 MB.")
            datos = b""
        try:
            texto = datos.decode("utf-8-sig")
            nombre = archivo.name
            st.caption(f"Se usará el contenido de **{archivo.name}** ({len(texto)} caracteres).")
        except UnicodeDecodeError:
            st.error("El archivo no está en UTF-8; conviértelo antes de subirlo.")
            texto = ""
    if st.button("Clasificar", type="primary"):
        if not texto.strip():
            st.error("No hay texto para clasificar.")
        else:
            res = predecir(pipe, texto, cfg)
            did = db.registrar_prediccion(con, texto, res, versiones, nombre)
            st.session_state.ultimo = {"id": did, "texto": texto, "res": res}
            st.rerun()

    u = st.session_state.ultimo
    if u:
        res = u["res"]
        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Top-1", res["DocumentTypePredicted"], f"{res['ProbabilityTop1']:.0%}", delta_color="off")
        m2.metric("Top-2", res["Top2Class"], f"{res['ProbabilityTop2']:.0%}", delta_color="off")
        m3.metric("Margen", f"{res['ProbabilityMargin']:.2f}")
        m4.metric("Ruta", "A · automática" if res["Route"] == "A" else "B · revisión humana")
        if res["Route"] == "A":
            st.success(f"{u['id']} cumplió todas las condiciones y se archivó como {res['DocumentTypePredicted']}.")
        else:
            if res["DocumentTypePredicted"] == CLASE_UNKNOWN:
                st.error(f"{u['id']}: el modelo cree que el documento **no pertenece al catálogo**. "
                         "Nunca se archiva solo; una persona debe decidir.")
            st.warning(f"{u['id']} quedó **pendiente de revisión** por estos motivos:")
            _mostrar_motivos(res["RouteReasons"])
        st.caption(f"Tokens: {res['tokens']} · en vocabulario: {res['tokens_conocidos']} "
                   f"({res['cobertura_vocabulario']:.0%}) · P(UNKNOWN): {res['probabilidad_unknown']:.0%} · "
                   f"umbral {res['ThresholdUsed']:.2f} · margen mínimo {res['MarginUsed']:.2f}")
        st.bar_chart(pd.Series(res["probabilidades"], name="probabilidad"))
        st.caption("Términos con más peso: " + (", ".join(terminos_clave(pipe, u["texto"])) or "ninguno"))
        with st.expander("Versiones registradas con esta predicción"):
            st.json(versiones)

        fila = db.predicciones(con).set_index("DocumentID").loc[u["id"]]
        if fila["ValidationStatus"] == "PENDIENTE":
            st.markdown("**Revisión humana** (la decisión de la persona prevalece sobre el modelo)")
            _formulario_revision(u["id"], res["DocumentTypePredicted"], "ultimo")
        elif fila["ValidationStatus"] != "AUTOMATICO":
            st.info(f"Revisado por {fila['ValidatedBy']}: {fila['FinalValidatedCategory']} ({fila['ValidationStatus']}).")

        st.markdown("**Documentos similares del dataset** (similitud coseno sobre TF-IDF; solo evidencia de apoyo, "
                    "no interviene en la clase ni en la ruta)")
        sim = similares(pipe, df, u["texto"], 3)
        sim["similitud"] = sim["similitud"].round(3)
        sim[COL_TEXTO] = sim[COL_TEXTO].str.slice(0, 160)
        st.dataframe(sim.rename(columns={COL_ID: "Documento", COL_TEXTO: "Texto", COL_CLASE: "Tipo",
                                         "similitud": "Similitud", "terminos_compartidos": "Términos en común"}),
                     hide_index=True, width="stretch")

# ---------- 2. Bandeja de revisión ----------
with tab_pend:
    st.subheader("Bandeja de revisión (Ruta B)")
    pend = db.predicciones(con, "PENDIENTE")
    if pend.empty:
        st.info("No hay documentos pendientes.")
    if not revisor.strip() and not pend.empty:
        st.info("Escribe tu nombre en la barra lateral para registrar decisiones.")
    for r in pend.itertuples():
        with st.container(border=True):
            st.write(f"**{r.DocumentID}** {('· ' + r.OriginalFileName) if r.OriginalFileName else ''} · sugerida: "
                     f"*{r.DocumentTypePredicted}* ({r.ProbabilityTop1:.0%}) · segunda: *{r.Top2Class}* "
                     f"({r.ProbabilityTop2:.0%}) · margen {r.ProbabilityMargin:.2f}")
            _mostrar_motivos(r.RouteReasons)
            with st.expander("Texto"):
                st.text(r.ExtractedText[:3000])
            _formulario_revision(r.DocumentID, r.DocumentTypePredicted, r.DocumentID)

# ---------- 3. Repositorio ----------
with tab_repo:
    st.subheader("Repositorio")
    hist = df[[COL_ID, COL_TEXTO, COL_CLASE]].assign(origen="dataset sintético", estado="etiquetado")
    nuevos = preds.assign(**{COL_ID: preds["DocumentID"], COL_TEXTO: preds["ExtractedText"],
                             COL_CLASE: preds["FinalValidatedCategory"].fillna(preds["DocumentTypePredicted"]),
                             "origen": "clasificado en la app", "estado": preds["ValidationStatus"]})
    repo = pd.concat([hist, nuevos[[COL_ID, COL_TEXTO, COL_CLASE, "origen", "estado"]]], ignore_index=True)
    f1, f2, f3 = st.columns([3, 1, 1])
    consulta = f1.text_input("Buscar por contenido", placeholder="p. ej. 'peso bruto pallet'")
    fcat = f2.selectbox("Tipo", ["Todos"] + clases)
    fori = f3.selectbox("Origen", ["Todos", "dataset sintético", "clasificado en la app"])
    datos = repo
    if fcat != "Todos":
        datos = datos[datos[COL_CLASE] == fcat]
    if fori != "Todos":
        datos = datos[datos["origen"] == fori]
    if consulta.strip() and len(datos):
        tf = pipe.named_steps["tfidf"]
        sims = cosine_similarity(tf.transform([consulta]), tf.transform(datos[COL_TEXTO]))[0]
        datos = datos.assign(relevancia=sims).query("relevancia > 0").sort_values("relevancia", ascending=False)
    if datos.empty:
        st.info("No se encontraron documentos con esos criterios.")
    else:
        st.caption(f"{len(datos)} documentos")
        st.dataframe(datos.assign(**{COL_TEXTO: datos[COL_TEXTO].str.slice(0, 200)}), hide_index=True, width="stretch")

# ---------- 4. Grafo ----------
with tab_grafo:
    st.subheader("Grafo de conocimiento")
    st.caption("Nodos: Documento (círculo), Tipo de documento (caja), Término clave (elipse). "
               "Relaciones: pertenece a, contiene, es similar a (peso = similitud coseno).")
    modo = st.radio("Vista", ["Por tipo", "Vecindad de un documento", "Último documento clasificado"], horizontal=True)
    html = resumen = None
    if modo == "Por tipo":
        cat = st.selectbox("Tipo", clases, key="g_cat")
        html, resumen = grafo.construir(df, pipe, categoria=cat)
    elif modo == "Vecindad de un documento":
        rid = st.selectbox("Documento", list(df[COL_ID]), key="g_rep")
        st.text(df.set_index(COL_ID).loc[rid, COL_TEXTO][:600])
        html, resumen = grafo.construir(df, pipe, foco=rid)
    else:
        u = st.session_state.ultimo
        if not u:
            st.info("Clasifica un documento en la pestaña **Clasificar** para ver sus conexiones.")
        else:
            html, resumen = grafo.construir(df, pipe, nuevo={"texto": u["texto"],
                                                             "categoria": u["res"]["DocumentTypePredicted"],
                                                             "confianza": u["res"]["ProbabilityTop1"]})
    if html:
        st.iframe(html, height=590)
        st.caption(f"Nodos: {resumen['nodos']} · Relaciones: {resumen['relaciones']}")

# ---------- 5. Métricas y modelos ----------
with tab_met:
    st.subheader("Evaluación agrupada por familia de plantilla")
    st.error(f"⚠️ {BANNER} 3 familias de plantilla por clase; 5 de 9 clases objetivo.")
    if RUTA_METRICAS.exists():
        met = json.loads(RUTA_METRICAS.read_text(encoding="utf-8"))
        reps = pd.DataFrame(met["evaluacion_agrupada"]["repeticiones"]).drop(columns="index", errors="ignore")
        a, b, c, d = st.columns(4)
        a.metric("F1 macro (media 5 rep.)", f"{reps['f1_macro'].mean():.2f}")
        b.metric("F1 macro peor pliegue", f"{min(p['f1_macro'] for p in met['evaluacion_agrupada']['pliegues']):.2f}")
        c.metric("Recall UNKNOWN (media)", f"{reps['unknown_recall'].mean():.2f}")
        rec = met["recomendacion"]
        d.metric("Cobertura Ruta A recomendada", f"{rec['cobertura_a_media']:.0%}")
        st.caption(f"Umbral recomendado {rec['umbral']:.2f}, margen {rec['margen']:.2f} ({rec['criterio']}). "
                   f"Generado {met['entorno']['generado']}. Detalle completo en docs/metricas_aduanas.md "
                   "(regenerar con `python generar_metricas.py`).")
        st.dataframe(pd.DataFrame(met["dejar_una_familia_fuera"]).drop(columns="index", errors="ignore"),
                     hide_index=True, width="stretch")
    else:
        st.info("Ejecuta `python generar_metricas.py` para generar las métricas.")

    st.divider()
    st.subheader("Revisiones y aprobación para reentrenamiento")
    st.caption("Una corrección solo entra al reentrenamiento después de una revisión de calidad de etiqueta (aprobación).")
    revs = db.revisiones(con)
    if revs.empty:
        st.info("Aún no hay revisiones humanas.")
    else:
        st.dataframe(revs, hide_index=True, width="stretch")
        ultimas = revs.groupby("DocumentID")["id"].max()
        pend_apr = revs[(revs["ApprovedForRetraining"] == 0) & revs["id"].isin(ultimas)]
        if len(pend_apr):
            etiquetas = {r.id: f"#{r.id} · {r.DocumentID} · {r.OriginalPrediction} → {r.FinalDecision} · {r.ReasonCode}"
                         for r in pend_apr.itertuples()}
            sel = st.selectbox("Revisión a aprobar", list(etiquetas), format_func=etiquetas.get)
            if st.button("Aprobar para reentrenamiento"):
                try:
                    db.aprobar_para_reentrenamiento(con, int(sel), revisor)
                    st.rerun()
                except db.ErrorRevision as e:
                    st.error(str(e))

    st.divider()
    st.subheader("Versiones de modelo")
    st.caption(f"Activa: **{version_activa}** · entrenada con {manifiesto['n_entrenamiento']} documentos "
               f"({manifiesto['n_correcciones']} correcciones). El modelo base excluye el holdout fijo.")
    aprobadas = db.correcciones_aprobadas(con)
    st.write(f"Correcciones aprobadas disponibles: **{len(aprobadas)}**")
    if st.button("Entrenar versión candidata", disabled=aprobadas.empty):
        try:
            st.session_state.candidata = rt.entrenar_candidato(df, aprobadas, catalogo, CONFIG_DEFECTO, DIR_MODELOS)
        except rt.SinCorreccionesAprobadas as e:
            st.error(str(e))
    cand = st.session_state.get("candidata")
    if cand:
        st.markdown(f"**Candidata {cand['candidata']}** vs. **activa {cand['activa']}** en el holdout fijo")
        comp = pd.DataFrame({"activa": {k: v for k, v in cand["activa_metricas"].items() if k != "recall_por_clase"},
                             "candidata": {k: v for k, v in cand["candidata_metricas"].items() if k != "recall_por_clase"}})
        st.dataframe(comp, width="stretch")
        for e in cand["excluidas"]:
            st.caption(f"Excluida: {e}")
        for blq in cand["bloqueos"]:
            st.error(f"Bloqueo: {blq}")
        for av in cand["regresiones_por_clase"]:
            st.warning(f"Regresión por clase: {av}")
        acepta = st.checkbox("Revisé y acepto las regresiones por clase", disabled=not cand["regresiones_por_clase"])
        if st.button("Activar candidata", disabled=not cand["puede_activarse"] or cand["candidata"] == cand["activa"]):
            try:
                rt.activar_candidata(cand["candidata"], revisor or "sin nombre", acepta, DIR_MODELOS)
                st.session_state.candidata = None
                st.success("Versión activada.")
                st.rerun()
            except RuntimeError as e:
                st.error(str(e))
    previas = [v for v in dict.fromkeys(reversed(reg.versiones_activadas(DIR_MODELOS))) if v != version_activa]
    if previas:
        with st.expander("Volver a una versión anterior (rollback)"):
            v = st.selectbox("Versión", previas)
            if st.button("Revertir"):
                reg.revertir_a(v, revisor or "sin nombre", DIR_MODELOS)
                st.rerun()
