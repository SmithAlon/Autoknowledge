# Guía de etiquetado — Fase 1 (tipo de documento aduanero)

Versión del catálogo: ver `catalog_version` en [data/customs_v1/label_catalog.json](../data/customs_v1/label_catalog.json).
Esta guía sigue `phase_1_document_classification/dataset_and_labeling.md` del roadmap.

> La etiqueta dice **qué tipo de documento es**. No valida su contenido, no clasifica fracciones
> arancelarias, no autoriza despachos y no emite conclusiones legales.

## Unidad de etiquetado

Un documento completo (un archivo `.txt` con el texto extraído), no párrafos sueltos.

## Reglas

1. **Una sola clase principal por documento.** Elige la clase por el propósito y la estructura del documento, no por una palabra suelta.
2. **No etiquetes por el nombre del archivo.**
3. **Documentos mixtos** (p. ej. factura y lista de empaque en el mismo texto): asigna la clase dominante y **márcalo como mixto** en `notes` (y en la app, con la razón `DOCUMENTO_MIXTO`). Un documento mixto no debe entrar a reentrenamiento sin segunda revisión.
4. **`UNKNOWN_OR_OUT_OF_DOMAIN`** se usa cuando el documento no pertenece a ninguna clase `ACTIVE` del catálogo, incluido el caso de clases `POSTPONED` (inventario, recibo de almacén, permiso/certificado, prueba de entrega): mientras estén pospuestas, se etiquetan como UNKNOWN y se marcan como **candidato a nueva categoría**.
5. **Casos ambiguos** requieren segunda revisión antes de aprobarse para reentrenamiento.
6. Cada cambio de definición o de clases crea una **nueva versión del catálogo**; la versión efectiva se deriva del hash del archivo.

## Clases activas (resumen)

| Clase | Qué la distingue | Confusión frecuente |
|---|---|---|
| `PEDIMENTO` | Operación aduanera: aduana, importador, referencia, partidas | Factura (si trae precios) |
| `COMMERCIAL_INVOICE` | Vendedor, comprador, precio unitario, importe | Lista de empaque, cotización |
| `PACKING_LIST` | Bultos, pallets, pesos y dimensiones, sin precios | Factura |
| `BILL_OF_LADING_OR_WAYBILL` | Shipper/consignee/carrier, BOL, AWB, guía | **Carta Porte** (ver nota) |
| `CARTA_PORTE` | Autotransporte, unidad, operador, origen/destino | Guía / BOL |
| `UNKNOWN_OR_OUT_OF_DOMAIN` | Todo lo que no es del catálogo | Cotizaciones y reportes con cantidades |

Definiciones completas, pistas positivas y negativas: en el catálogo JSON.

**Nota de ambigüedad conocida:** la familia sintética `WAYBILL_MINIMAL_BI` (B03) incluye documentos titulados
«CARTA DE PORTE INTERNA DE PRUEBA» etiquetados como `BILL_OF_LADING_OR_WAYBILL`. Con documentos reales esta
frontera debe definirse con el área de operaciones antes de etiquetar.

## Calidad del dataset (a revisar en cada versión)

Duplicados y casi duplicados, distribución por clase, texto vacío o muy corto, codificación, idioma por clase,
proporción sintético/real y **concentración de plantillas por clase**. El split de evaluación siempre se hace por
`template_group` (ver [metricas_aduanas.md](metricas_aduanas.md)).
