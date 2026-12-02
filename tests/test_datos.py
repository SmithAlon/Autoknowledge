"""Cargador del dataset aduanero y catálogo de etiquetas."""
import pandas as pd
import pytest

from src.datos_aduanas import (COLUMNAS_ROADMAP, GRUPOS_HOLDOUT_FIJO, ErrorValidacionDatos, cargar_catalogo,
                               cargar_dataset_aduanas, particion_holdout, version_dataset)


def _meta(ruta):
    return pd.read_csv(ruta / "metadata.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)


def _guardar(meta, ruta):
    meta.to_csv(ruta / "metadata.csv", index=False, encoding="utf-8-sig")


def test_carga_valida_y_hechos_del_dataset(df):
    assert len(df) == 110
    assert set(COLUMNAS_ROADMAP) <= set(df.columns)
    assert df["final_category"].value_counts().to_dict() == {
        "UNKNOWN_OR_OUT_OF_DOMAIN": 35, "PEDIMENTO": 15, "COMMERCIAL_INVOICE": 15, "PACKING_LIST": 15,
        "BILL_OF_LADING_OR_WAYBILL": 15, "CARTA_PORTE": 15}
    assert df["template_group"].nunique() == 22 and (df.groupby("template_group").size() == 5).all()
    assert df["language"].value_counts().to_dict() == {"ES": 40, "EN": 40, "BI": 30}
    assert df["record_id"].iloc[0] == "P01-V01"  # el BOM no contamina el nombre de la primera columna
    assert df["is_synthetic"].all()


def test_catalogo_activas_y_pospuestas():
    cat = cargar_catalogo()
    assert len(cat.activas) == 6 and "UNKNOWN_OR_OUT_OF_DOMAIN" in cat.activas
    assert set(cat.pospuestas) == {"INVENTORY_REPORT", "WAREHOUSE_RECEIPT", "PERMIT_OR_CERTIFICATE", "PROOF_OF_DELIVERY"}
    assert all(cat.clase(c)["motivo_pospuesto"] for c in cat.pospuestas)
    assert cat.version.startswith(cat.version_declarada + "-")


def test_falla_texto_vacio(copia_dataset):
    (copia_dataset / "documents" / "P01-V01.txt").write_text("   \n", encoding="utf-8")
    with pytest.raises(ErrorValidacionDatos, match="P01-V01: texto vacío"):
        cargar_dataset_aduanas(copia_dataset)


def test_falla_etiqueta_desconocida(copia_dataset):
    m = _meta(copia_dataset)
    m.loc[0, "final_category"] = "FACTURA_RARA"
    _guardar(m, copia_dataset)
    with pytest.raises(ErrorValidacionDatos, match="no está en el catálogo"):
        cargar_dataset_aduanas(copia_dataset)


def test_falla_etiqueta_pospuesta(copia_dataset):
    m = _meta(copia_dataset)
    m.loc[0, "final_category"] = "INVENTORY_REPORT"
    _guardar(m, copia_dataset)
    with pytest.raises(ErrorValidacionDatos, match="POSTPONED"):
        cargar_dataset_aduanas(copia_dataset)


def test_falla_archivo_faltante(copia_dataset):
    (copia_dataset / "documents" / "I02-V03.txt").unlink()
    with pytest.raises(ErrorValidacionDatos, match="no existe el archivo I02-V03.txt"):
        cargar_dataset_aduanas(copia_dataset)


def test_falla_id_duplicado(copia_dataset):
    m = _meta(copia_dataset)
    m.loc[1, "record_id"] = m.loc[0, "record_id"]
    _guardar(m, copia_dataset)
    with pytest.raises(ErrorValidacionDatos, match="record_id duplicado"):
        cargar_dataset_aduanas(copia_dataset)


def test_falla_no_sintetico(copia_dataset):
    m = _meta(copia_dataset)
    m.loc[5, "is_synthetic"] = "False"
    _guardar(m, copia_dataset)
    with pytest.raises(ErrorValidacionDatos, match="is_synthetic"):
        cargar_dataset_aduanas(copia_dataset)


def test_reporta_todos_los_problemas_juntos(copia_dataset):
    (copia_dataset / "documents" / "P01-V01.txt").write_text("", encoding="utf-8")
    (copia_dataset / "documents" / "I02-V03.txt").unlink()
    with pytest.raises(ErrorValidacionDatos, match="2 problema"):
        cargar_dataset_aduanas(copia_dataset)


def test_version_dataset_cambia_con_el_contenido(copia_dataset):
    v1 = version_dataset(copia_dataset)
    assert v1 == version_dataset(copia_dataset)
    p = copia_dataset / "documents" / "P01-V01.txt"
    p.write_text(p.read_text(encoding="utf-8") + "x", encoding="utf-8")
    assert version_dataset(copia_dataset) != v1


def test_holdout_fijo_sin_grupos_compartidos(df):
    tr, ho = particion_holdout(df)
    assert set(ho["template_group"]) == set(GRUPOS_HOLDOUT_FIJO)
    assert not set(tr["template_group"]) & set(ho["template_group"])
    assert set(tr["final_category"]) == set(ho["final_category"])  # todas las clases en ambos lados
