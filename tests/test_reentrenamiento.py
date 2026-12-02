"""Compuerta de reentrenamiento: solo correcciones aprobadas, versión nueva, comparación en holdout fijo."""
import pytest

from src import db
from src import registro_modelos as reg
from src import reentrenamiento as rt
from src.datos_aduanas import cargar_catalogo, particion_holdout
from src.model import predecir

CAT = cargar_catalogo()


@pytest.fixture
def entorno(tmp_path, df):
    modelos = tmp_path / "models"
    base = rt.asegurar_modelo_base(df, CAT, directorio=modelos)
    con = db.conectar(tmp_path / "t.db")
    pipe, man = reg.cargar(base, modelos)
    vers = {"ModelVersion": base, "VectorizerVersion": man["VectorizerVersion"], "DatasetVersion": man["DatasetVersion"],
            "LabelCatalogVersion": CAT.version, "PreprocessingVersion": man["PreprocessingVersion"]}
    yield {"modelos": modelos, "base": base, "con": con, "pipe": pipe, "vers": vers}
    con.close()


def _corregir(e, texto, clase, aprobar):
    r = predecir(e["pipe"], texto)
    did = db.registrar_prediccion(e["con"], texto, r, e["vers"])
    accion = "CONFIRMAR" if r["DocumentTypePredicted"] == clase else "CORREGIR"
    rid = db.revisar(e["con"], did, "ana", accion, clase if accion == "CORREGIR" else None,
                     "CONFIRMA_MODELO" if accion == "CONFIRMAR" else "CLASE_INCORRECTA", CAT.activas)
    if aprobar:
        db.aprobar_para_reentrenamiento(e["con"], rid, "jefa")


CARTA_NUEVA = """CARTA PORTE TRASLADO NACIONAL
Transportista Fletes del Golfo
Autotransporte federal de carga
Origen Veracruz Destino Puebla
Mercancias cajas de refacciones
Peso 900 kg Unidad placas 12-XY-90 Operador Rosa Diaz"""


def test_modelo_base_persistido_y_sin_holdout(entorno, df):
    _, man = reg.cargar(entorno["base"], entorno["modelos"])
    assert reg.version_activa(entorno["modelos"]) == entorno["base"]
    assert man["n_entrenamiento"] == len(particion_holdout(df)[0])
    # segunda llamada no reentrena ni cambia la activa
    assert rt.asegurar_modelo_base(df, CAT, directorio=entorno["modelos"]) == entorno["base"]


def test_compuerta_rechaza_correcciones_no_aprobadas(entorno, df):
    _corregir(entorno, CARTA_NUEVA, "CARTA_PORTE", aprobar=False)
    assert len(db.revisiones(entorno["con"])) == 1
    with pytest.raises(rt.SinCorreccionesAprobadas):
        rt.entrenar_candidato(df, db.correcciones_aprobadas(entorno["con"]), CAT, directorio=entorno["modelos"])
    assert len(reg.listar(entorno["modelos"])) == 1  # no se creó ninguna versión


def test_candidato_es_version_nueva_y_no_cambia_la_activa(entorno, df):
    _corregir(entorno, CARTA_NUEVA, "CARTA_PORTE", aprobar=True)
    res = rt.entrenar_candidato(df, db.correcciones_aprobadas(entorno["con"]), CAT, directorio=entorno["modelos"])
    assert res["candidata"] != entorno["base"] and res["activa"] == entorno["base"]
    assert reg.version_activa(entorno["modelos"]) == entorno["base"]
    assert len(reg.listar(entorno["modelos"])) == 2
    _, man = reg.cargar(res["candidata"], entorno["modelos"])
    assert man["n_correcciones"] == 1 and man["basado_en"] == entorno["base"] and "compuerta" in man
    assert set(res) >= {"bloqueos", "regresiones_por_clase", "puede_activarse", "activa_metricas", "candidata_metricas"}


def test_correccion_casi_igual_al_holdout_se_excluye(entorno, df):
    _, ho = particion_holdout(df)
    _corregir(entorno, ho["extracted_text"].iloc[0] + "\nNota interna", ho["final_category"].iloc[0], aprobar=True)
    with pytest.raises(rt.SinCorreccionesAprobadas, match="holdout"):
        rt.entrenar_candidato(df, db.correcciones_aprobadas(entorno["con"]), CAT, directorio=entorno["modelos"])


def test_compuerta_bloquea_si_empeora_y_permite_rollback(entorno):
    act = {"f1_macro": 0.8, "unknown_recall": 1.0, "fp_criticos": 0, "recall_por_clase": {"A": 1.0}}
    peor = {"f1_macro": 0.7, "unknown_recall": 0.9, "fp_criticos": 2, "recall_por_clase": {"A": 0.6}}
    comp = rt.comparar(act, peor)
    assert not comp["puede_activarse"] and len(comp["bloqueos"]) == 3 and comp["regresiones_por_clase"]
    with pytest.raises(ValueError, match="nunca estuvo activa"):
        reg.revertir_a("modelo-inexistente", "ana", entorno["modelos"])
    reg.revertir_a(entorno["base"], "ana", entorno["modelos"])
    assert reg.version_activa(entorno["modelos"]) == entorno["base"]


def test_activar_candidata_requiere_aceptar_regresiones(entorno, tmp_path):
    reg.actualizar_manifiesto(entorno["base"], {"compuerta": {"bloqueos": [], "regresiones_por_clase": ["x"]}},
                              entorno["modelos"])
    with pytest.raises(RuntimeError, match="aceptarse"):
        rt.activar_candidata(entorno["base"], "ana", False, entorno["modelos"])
    rt.activar_candidata(entorno["base"], "ana", True, entorno["modelos"])
