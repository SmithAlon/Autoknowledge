"""Escenarios obligatorios del roadmap (evaluation_and_thresholds.md) para el clasificador aduanero.

Los textos están escritos a mano (no salen del dataset) y el resultado esperado de cada caso se definió
ANTES de ejecutar el modelo. Se usa el modelo base de la app (entrenado sin el holdout fijo) y la
configuración de ruteo por defecto. Uso:  python -m tests.casos_prueba  (escribe docs/resultados_escenarios.md)
"""
from __future__ import annotations

import re
from pathlib import Path

from src.datos_aduanas import CLASE_UNKNOWN, cargar_dataset_aduanas, particion_holdout
from src.evaluacion_aduanas import ADVERTENCIA, dejar_una_familia_fuera
from src.model import COL_ID, COL_TEXTO, CONFIG_DEFECTO, entrenar, predecir

RAIZ = Path(__file__).resolve().parent.parent

TIPICOS = {
    "PEDIMENTO": """PEDIMENTO
Numero de pedimento 26 47 3082 6001234
Aduana Nuevo Laredo
Tipo de operacion IMPORTACION
Clave de pedimento A1
Importador Comercializadora del Norte, S.A. de C.V.
Agente aduanal Juan Perez
Partidas 3
Mercancia conectores electricos
Peso bruto 850 kg""",
    "COMMERCIAL_INVOICE": """COMMERCIAL INVOICE
Invoice No. 88231
Seller Acme Parts Inc.
Buyer Distribuidora del Bajio S.A. de C.V.
Description | Quantity | Unit Price | Amount
Steel bolts | 1,200 pieces | USD 0.40 | USD 480.00
Currency USD
Incoterm FCA Laredo""",
    "PACKING_LIST": """PACKING LIST
Shipment SHP-99812
Ship From Acme Parts Inc.
Package | Description | Quantity | Net Weight | Gross Weight
Pallet 1 | Steel bolts | 600 pieces | 210 kg | 230 kg
Pallet 2 | Steel bolts | 600 pieces | 210 kg | 230 kg
Total Packages 2
Dimensions 120 x 100 x 90 cm""",
    "BILL_OF_LADING_OR_WAYBILL": """BILL OF LADING
BOL Number 554120
Shipper Acme Parts Inc.
Consignee Distribuidora del Bajio
Carrier Interstate Freight LLC
Origin Dallas, Texas Destination Laredo, Texas
Pieces 24 Weight 1,150 kg
Freight Terms Prepaid
Trailer TR-4410 Seal 88812""",
    "CARTA_PORTE": """CARTA PORTE
Complemento Carta Porte del CFDI de traslado
Transportista Fletes Rapidos del Centro, S.A. de C.V.
Autotransporte federal
Origen Queretaro, Queretaro Destino Monterrey, Nuevo Leon
Mercancias tornillos de acero
Cantidad 1200 piezas Peso 460 kg
Unidad placas 45-AB-12
Operador Carlos Mendez""",
    CLASE_UNKNOWN: """Minuta de la reunion semanal del equipo de ventas.
Se reviso el calendario de capacitacion y la disponibilidad de salas.
Acuerdos: preparar la presentacion del jueves y enviar la agenda a los asistentes.""",
}

AMBIGUO = """Documento de embarque
Referencia 4410
Mercancia tornillos
Cantidad 1200 piezas
Peso 460 kg
Origen Laredo Destino Monterrey"""

BILINGUE = """FACTURA COMERCIAL / COMMERCIAL INVOICE
No. 7781
Vendedor Seller Acme Parts Inc.
Comprador Buyer Distribuidora del Bajio
Descripcion Description tornillos de acero steel bolts
Cantidad Qty 1200
Precio unitario Unit Price USD 0.40
Importe Amount USD 480.00"""

FUERA_DE_DOMINIO = ("El equipo de futbol gano el campeonato anoche y miles de aficionados festejaron en la plaza "
                    "principal de la ciudad hasta la madrugada con musica y fuegos artificiales.")

MIXTO = TIPICOS["PEDIMENTO"] + """
SOLICITUD DE VACACIONES
Empleado Laura Gomez
Departamento Recursos Humanos
Dias solicitados 5
Motivo descanso familiar"""

MUY_CORTO = "Factura 123"

SIN_VOCABULARIO = "Zxqv plorb wendak trimuluz kafnor velbish quontar mirsk dravel ophunk silbra kretto naumple frisk"


def _casi_duplicado(texto: str) -> str:
    """Cambia todos los números: misma plantilla, valores distintos."""
    return re.sub(r"\d", lambda m: str((int(m.group()) + 3) % 10), texto)


def _dañado(texto: str) -> str:
    """Degradación estilo OCR: O->0, l->1, I->1, y se pierden los saltos de línea."""
    return texto.replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1").replace("\n", " ")


def casos(df) -> list[tuple]:
    """(nombre, texto, esperado (descripción), función(res) -> bool)."""
    base = df.set_index(COL_ID)[COL_TEXTO]
    out = [(f"1. Típico {c}", t, f"Top-1 = {c}" + (" y Ruta B" if c == CLASE_UNKNOWN else ""),
            (lambda r, c=c: r["DocumentTypePredicted"] == c and (c != CLASE_UNKNOWN or r["Route"] == "B")))
           for c, t in TIPICOS.items()]
    out += [
        ("2. Ambiguo (sin título; podría ser guía, carta porte o lista de empaque)", AMBIGUO, "Ruta B",
         lambda r: r["Route"] == "B"),
        ("3. Bilingüe (factura ES/EN)", BILINGUE, "Top-1 = COMMERCIAL_INVOICE",
         lambda r: r["DocumentTypePredicted"] == "COMMERCIAL_INVOICE"),
        ("4. Fuera de dominio (noticia deportiva)", FUERA_DE_DOMINIO, "Ruta B",
         lambda r: r["Route"] == "B"),
        ("5. Tema mixto (pedimento + solicitud de vacaciones)", MIXTO, "Ruta B", lambda r: r["Route"] == "B"),
        ("6. Muy corto", MUY_CORTO, "Ruta B con TEXTO_DEMASIADO_CORTO",
         lambda r: r["Route"] == "B" and "TEXTO_DEMASIADO_CORTO" in r["RouteReasons"]),
        ("7. Sin vocabulario conocido", SIN_VOCABULARIO, "Ruta B con SIN_VOCABULARIO_CONOCIDO",
         lambda r: r["Route"] == "B" and "SIN_VOCABULARIO_CONOCIDO" in r["RouteReasons"]),
        ("8. Casi duplicado de plantilla conocida (P01-V01 con otros números)", _casi_duplicado(base["P01-V01"]),
         "Top-1 = PEDIMENTO", lambda r: r["DocumentTypePredicted"] == "PEDIMENTO"),
        ("9. Texto dañado (CP01-V02 con O→0, l→1, sin saltos: «CARTA P0RTE»)", _dañado(base["CP01-V02"]),
         "Nunca Ruta A con clase equivocada (correcto o Ruta B)",
         lambda r: r["DocumentTypePredicted"] == "CARTA_PORTE" or r["Route"] == "B"),
    ]
    return out


def ejecutar(cfg=CONFIG_DEFECTO) -> list[dict]:
    df = cargar_dataset_aduanas()
    pipe = entrenar(particion_holdout(df)[0])
    filas = []
    for nombre, texto, esperado, cumple in casos(df):
        r = predecir(pipe, texto, cfg)
        filas.append({"caso": nombre, "esperado": esperado, "top1": r["DocumentTypePredicted"],
                      "p1": r["ProbabilityTop1"], "top2": r["Top2Class"], "margen": r["ProbabilityMargin"],
                      "ruta": r["Route"], "motivos": r["RouteReasons"], "cumple": bool(cumple(r))})
    return filas


def plantilla_nueva(cfg=CONFIG_DEFECTO):
    """10. Plantilla nueva de una clase conocida: dejar cada familia fuera. Esperado: 0 documentos en Ruta A
    con clase equivocada."""
    return dejar_una_familia_fuera(cargar_dataset_aduanas(), cfg)


def a_markdown(filas: list[dict], loto) -> str:
    out = ["# Resultados de los escenarios obligatorios (Fase 1)", "", f"> **{ADVERTENCIA}**", "",
           f"Modelo base de la app (sin holdout fijo) · ruteo `{CONFIG_DEFECTO.version}` "
           f"(umbral {CONFIG_DEFECTO.umbral}, margen {CONFIG_DEFECTO.margen_minimo}). "
           "Resultados esperados definidos antes de ejecutar. Regenerar: `python -m tests.casos_prueba`.", "",
           "| Caso | Esperado | Obtenido | ¿Cumple? |", "|---|---|---|---|"]
    for f in filas:
        ob = (f"{f['top1']} ({f['p1']:.0%}) · 2.ª {f['top2']} · margen {f['margen']:.2f} · Ruta {f['ruta']}"
              + (f" · {', '.join(f['motivos'])}" if f["motivos"] else ""))
        out.append(f"| {f['caso']} | {f['esperado']} | {ob} | {'Sí' if f['cumple'] else '**No**'} |")
    malos = loto[loto.ruta_a_erronea > 0]
    out.append(f"| 10. Plantilla nueva de clase conocida (22 familias, una a la vez) | 0 documentos en Ruta A con clase "
               f"equivocada | {int(loto.ruta_a_erronea.sum())} en Ruta A equivocados "
               f"({', '.join(malos.template_group) or '—'}); exactitud media {loto.exactitud.mean():.2f} | "
               f"{'Sí' if malos.empty else '**No**'} |")
    ok = sum(f["cumple"] for f in filas) + int(malos.empty)
    out += ["", f"**Casos que cumplen: {ok} de {len(filas) + 1}.**"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    md = a_markdown(ejecutar(), plantilla_nueva())
    (RAIZ / "docs" / "resultados_escenarios.md").write_text(md, encoding="utf-8")
    print(md)
