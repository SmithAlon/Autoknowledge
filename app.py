"""AutoKnowledge – clasificación y recuperación inteligente de reportes (Streamlit)."""
import pandas as pd
import streamlit as st

from src import db, grafo
from src.model import (UMBRAL_DEFECTO, cargar_dataset, entrenar, evaluar, predecir,
                       similares, terminos_clave)
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AutoKnowledge", page_icon="🗂️", layout="wide")

EJEMPLOS = {
    "Soporte Técnico": "El servidor principal dejó de responder y los usuarios no pueden acceder al sistema de inventarios.",
    "Finanzas": "Se recibió una factura de transporte que debe validarse antes de autorizar el pago.",
    "Recursos Humanos": "Una colaboradora solicita autorización para tomar tres días de vacaciones.",
    "Ambiguo": "Se solicita revisar el costo y la instalación de las licencias para el personal nuevo.",
}


# ---------- estado ----------
@st.cache_resource
def _conexion():
    con = db.conectar()
    db.inicializar(con, cargar_dataset())
    return con


con = _conexion()
if "pipe" not in st.session_state:
    base = cargar_dataset()
    st.session_state.pipe = entrenar(base)
    st.session_state.eval_base = evaluar(base)
    st.session_state.eval_actual = st.session_state.eval_base
    st.session_state.n_entrenamiento = len(base)
    st.session_state.ultimo = None

pipe = st.session_state.pipe
clases = list(pipe.classes_)

# ---------- barra lateral ----------
st.sidebar.title("🗂️ AutoKnowledge")
st.sidebar.caption("Clasificación y recuperación de reportes operativos")
umbral = st.sidebar.slider("Umbral de confianza (Track A / B)", 0.40, 0.90, UMBRAL_DEFECTO, 0.05,
                           help="Con confianza igual o mayor al umbral el reporte se archiva solo (Track A). "
                                "Con menor confianza queda pendiente de revisión humana (Track B).")
repo = db.reportes(con)
st.sidebar.metric("Reportes en el repositorio", len(repo))
st.sidebar.metric("Pendientes de revisión", int((repo["estado"] == "pendiente").sum()))
st.sidebar.caption(f"Modelo: TF-IDF + Regresión Logística · entrenado con {st.session_state.n_entrenamiento} reportes")

tab_clas, tab_pend, tab_repo, tab_grafo, tab_met = st.tabs(
    ["📝 Clasificar", "📥 Pendientes", "🔎 Repositorio", "🕸️ Grafo", "📊 Métricas y reentrenamiento"])

# ---------- 1. Clasificar ----------
with tab_clas:
    st.subheader("Clasificar y archivar un reporte")
    c1, c2 = st.columns([3, 1])
    with c2:
        ej = st.selectbox("Cargar un ejemplo", ["—"] + list(EJEMPLOS))
    with c1:
        texto = st.text_area("Texto del reporte", value="" if ej == "—" else EJEMPLOS[ej], height=110,
                             placeholder="Escribe o pega el texto del reporte operativo…")
    if st.button("Clasificar y archivar", type="primary"):
        if len(texto.split()) < 3:
            st.error("El reporte es demasiado corto. Escribe al menos 3 palabras.")
        else:
            res = predecir(pipe, texto, umbral)
            vec = pipe.named_steps["tfidf"].transform([texto])
            rid = db.archivar(con, texto, res["categoria"], res["confianza"], res["automatico"])
            st.session_state.ultimo = {"id": rid, "texto": texto, "res": res, "sin_vocab": vec.nnz == 0}
            st.rerun()

    u = st.session_state.ultimo
    if u:
        res = u["res"]
        st.divider()
        if u["sin_vocab"]:
            st.warning("El texto no contiene términos que el modelo conozca; la sugerencia no es confiable.")
        col_a, col_b = st.columns(2)
        col_a.metric("Categoría sugerida", res["categoria"])
        col_b.metric("Confianza", f"{res['confianza']:.0%}")
        if res["automatico"]:
            st.success(f"Ruta {res['ruta']}: el reporte {u['id']} se archivó automáticamente.")
        else:
            st.warning(f"Ruta {res['ruta']}: la confianza es menor al umbral ({umbral:.0%}). "
                       f"El reporte {u['id']} quedó **pendiente**; confírmalo o corrígelo abajo o en la pestaña Pendientes.")
        st.bar_chart(pd.Series(res["probabilidades"], name="probabilidad"))
        st.caption("Términos clave detectados: " + (", ".join(terminos_clave(pipe, u["texto"])) or "ninguno"))

        estado_actual = db.reportes(con).set_index("id").loc[u["id"], "estado"]
        if estado_actual != "validado":
            st.markdown("**Validación humana** (la decisión de la persona prevalece sobre el modelo)")
            final = st.selectbox("Categoría final", clases, index=clases.index(res["categoria"]), key="final_ultimo")
            if st.button("Confirmar categoría"):
                corrigio = db.validar(con, u["id"], final)
                st.session_state.ultimo["res"]["categoria"] = final
                st.toast("Corrección registrada" if corrigio else "Categoría confirmada")
                st.rerun()
        else:
            st.info("Reporte validado por una persona.")

        st.markdown("**Reportes similares recomendados** (similitud coseno sobre TF-IDF)")
        hist = cargar_dataset()
        sim = similares(pipe, hist, u["texto"], 3)
        sim["similitud"] = sim["similitud"].round(3)
        st.dataframe(sim.rename(columns={"id": "Reporte", "texto": "Texto", "categoria": "Categoría",
                                         "similitud": "Similitud", "terminos_compartidos": "Términos en común"}),
                     hide_index=True, width="stretch")

# ---------- 2. Pendientes ----------
with tab_pend:
    st.subheader("Bandeja de revisión (Track B)")
    pend = db.reportes(con, "pendiente")
    if pend.empty:
        st.info("No hay reportes pendientes. Los de baja confianza aparecerán aquí.")
    for r in pend.itertuples():
        with st.container(border=True):
            st.write(f"**{r.id}** · sugerida: *{r.categoria}* ({r.confianza:.0%})")
            st.write(r.texto)
            f = st.selectbox("Categoría final", clases, index=clases.index(r.categoria), key=f"sel_{r.id}")
            if st.button("Confirmar / corregir", key=f"btn_{r.id}"):
                corrigio = db.validar(con, r.id, f)
                st.toast(f"{r.id}: " + ("corrección registrada" if corrigio else "confirmada"))
                st.rerun()

# ---------- 3. Repositorio ----------
with tab_repo:
    st.subheader("Repositorio de reportes")
    f1, f2, f3 = st.columns([3, 1, 1])
    consulta = f1.text_input("Buscar por contenido", placeholder="p. ej. 'no puedo entrar a mi cuenta'")
    fcat = f2.selectbox("Categoría", ["Todas"] + clases)
    fest = f3.selectbox("Estado", ["Todos", "validado", "automatico", "pendiente"])
    datos = repo.copy()
    if fcat != "Todas":
        datos = datos[datos["categoria"] == fcat]
    if fest != "Todos":
        datos = datos[datos["estado"] == fest]
    if consulta.strip():
        tf = pipe.named_steps["tfidf"]
        sims = cosine_similarity(tf.transform([consulta]), tf.transform(datos["texto"]))[0] if len(datos) else []
        datos = datos.assign(relevancia=sims).query("relevancia > 0").sort_values("relevancia", ascending=False)
    if datos.empty:
        st.info("No se encontraron reportes con esos criterios.")
    else:
        st.caption(f"{len(datos)} reportes")
        st.dataframe(datos, hide_index=True, width="stretch")

# ---------- 4. Grafo ----------
with tab_grafo:
    st.subheader("Grafo de conocimiento")
    st.caption("Nodos: Reporte (círculo), Categoría (caja), Término clave (elipse). "
               "Relaciones: pertenece a, contiene, es similar a (peso = similitud coseno).")
    modo = st.radio("Vista", ["Por categoría", "Vecindad de un reporte", "Último reporte clasificado"], horizontal=True)
    hist = cargar_dataset()
    html = resumen = None
    if modo == "Por categoría":
        cat = st.selectbox("Categoría", clases, key="g_cat")
        html, resumen = grafo.construir(hist, pipe, categoria=cat)
    elif modo == "Vecindad de un reporte":
        rid = st.selectbox("Reporte", list(hist["id"]), key="g_rep")
        st.caption(hist.set_index("id").loc[rid, "texto"])
        html, resumen = grafo.construir(hist, pipe, foco=rid)
    else:
        u = st.session_state.ultimo
        if not u:
            st.info("Clasifica un reporte en la pestaña **Clasificar** para ver sus conexiones.")
        else:
            html, resumen = grafo.construir(hist, pipe, nuevo={"texto": u["texto"], "categoria": u["res"]["categoria"],
                                                               "confianza": u["res"]["confianza"]})
    if html:
        st.iframe(html, height=590)
        st.caption(f"Nodos: {resumen['nodos']} · Relaciones: {resumen['relaciones']}")

# ---------- 5. Métricas ----------
with tab_met:
    st.subheader("Evaluación del modelo")
    ev = st.session_state.eval_actual
    st.caption(f"Validación cruzada estratificada de 5 pliegues sobre {st.session_state.n_entrenamiento} reportes: "
               "cada reporte se predice con un modelo que no lo vio durante el entrenamiento.")
    m1, m2, m3, m4 = st.columns(4)
    macro = ev.reporte.loc["promedio macro"]
    m1.metric("Exactitud", f"{ev.accuracy:.1%}")
    m2.metric("Precision (macro)", f"{macro['precision']:.1%}")
    m3.metric("Recall (macro)", f"{macro['recall']:.1%}")
    m4.metric("F1-Score (macro)", f"{macro['f1']:.1%}")
    st.dataframe(ev.reporte.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}", "soporte": "{:.0f}"}),
                 width="stretch")
    st.markdown("**Matriz de confusión** (filas = categoría real, columnas = predicha)")
    st.dataframe(ev.matriz.style.background_gradient(cmap="Blues"), width="stretch")

    st.markdown("**¿Qué umbral conviene?** (sobre las predicciones de validación cruzada)")
    filas = []
    for u_ in [0.5, 0.6, 0.7, 0.8]:
        auto = ev.probas >= u_
        filas.append({"Umbral": f"{u_:.0%}", "Reportes archivados solos (Track A)": f"{auto.mean():.0%}",
                      "Exactitud en Track A": f"{ev.aciertos[auto].mean():.0%}" if auto.any() else "—",
                      "Exactitud en Track B": f"{ev.aciertos[~auto].mean():.0%}" if (~auto).any() else "—"})
    st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")

    st.divider()
    st.subheader("Correcciones y reentrenamiento")
    corr = db.correcciones(con)
    entren = db.datos_entrenamiento(con)
    nuevos = len(entren) - len(cargar_dataset())
    st.write(f"Correcciones registradas: **{len(corr)}** · Reportes nuevos validados por personas: **{nuevos}**")
    if not corr.empty:
        st.dataframe(corr, hide_index=True, width="stretch")
    if st.button("Reentrenar con histórico + reportes validados", disabled=nuevos == 0):
        antes = st.session_state.eval_actual
        st.session_state.pipe = entrenar(entren)
        st.session_state.eval_actual = evaluar(entren)
        st.session_state.n_entrenamiento = len(entren)
        despues = st.session_state.eval_actual
        st.success(f"Modelo reentrenado con {len(entren)} reportes. "
                   f"Exactitud: {antes.accuracy:.1%} → {despues.accuracy:.1%}. "
                   f"F1 macro: {antes.reporte.loc['promedio macro','f1']:.1%} → {despues.reporte.loc['promedio macro','f1']:.1%}.")
        st.caption("Nota: con pocos reportes nuevos la diferencia puede ser ruido estadístico.")
    if nuevos == 0:
        st.caption("Valida al menos un reporte nuevo (Pendientes o Clasificar) para habilitar el reentrenamiento.")
