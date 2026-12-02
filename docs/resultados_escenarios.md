# Resultados de los escenarios obligatorios (Fase 1)

> **⚠️ Dataset sintético, métricas no representan desempeño en producción. 110 documentos generados a partir de 22 familias de plantilla (3 por clase de documento); las variaciones dentro de una familia solo cambian números y pocas palabras.**

Modelo base de la app (sin holdout fijo) · ruteo `umbral-80cc8e59b2` (umbral 0.8, margen 0.3). Resultados esperados definidos antes de ejecutar. Regenerar: `python -m tests.casos_prueba`.

| Caso | Esperado | Obtenido | ¿Cumple? |
|---|---|---|---|
| 1. Típico PEDIMENTO | Top-1 = PEDIMENTO | PEDIMENTO (73%) · 2.ª UNKNOWN_OR_OUT_OF_DOMAIN · margen 0.59 · Ruta B · PROBABILIDAD_BAJA, SENAL_FUERA_DE_DOMINIO | Sí |
| 1. Típico COMMERCIAL_INVOICE | Top-1 = COMMERCIAL_INVOICE | COMMERCIAL_INVOICE (90%) · 2.ª UNKNOWN_OR_OUT_OF_DOMAIN · margen 0.84 · Ruta A | Sí |
| 1. Típico PACKING_LIST | Top-1 = PACKING_LIST | PACKING_LIST (91%) · 2.ª UNKNOWN_OR_OUT_OF_DOMAIN · margen 0.85 · Ruta A | Sí |
| 1. Típico BILL_OF_LADING_OR_WAYBILL | Top-1 = BILL_OF_LADING_OR_WAYBILL | BILL_OF_LADING_OR_WAYBILL (84%) · 2.ª UNKNOWN_OR_OUT_OF_DOMAIN · margen 0.76 · Ruta A | Sí |
| 1. Típico CARTA_PORTE | Top-1 = CARTA_PORTE | CARTA_PORTE (85%) · 2.ª UNKNOWN_OR_OUT_OF_DOMAIN · margen 0.79 · Ruta A | Sí |
| 1. Típico UNKNOWN_OR_OUT_OF_DOMAIN | Top-1 = UNKNOWN_OR_OUT_OF_DOMAIN y Ruta B | UNKNOWN_OR_OUT_OF_DOMAIN (84%) · 2.ª PACKING_LIST · margen 0.80 · Ruta B · SIN_VOCABULARIO_CONOCIDO, CLASE_UNKNOWN_PREDICHA | Sí |
| 2. Ambiguo (sin título; podría ser guía, carta porte o lista de empaque) | Ruta B | CARTA_PORTE (43%) · 2.ª UNKNOWN_OR_OUT_OF_DOMAIN · margen 0.15 · Ruta B · PROBABILIDAD_BAJA, MARGEN_BAJO, SENAL_FUERA_DE_DOMINIO | Sí |
| 3. Bilingüe (factura ES/EN) | Top-1 = COMMERCIAL_INVOICE | COMMERCIAL_INVOICE (92%) · 2.ª UNKNOWN_OR_OUT_OF_DOMAIN · margen 0.87 · Ruta A | Sí |
| 4. Fuera de dominio (noticia deportiva) | Ruta B | UNKNOWN_OR_OUT_OF_DOMAIN (79%) · 2.ª PACKING_LIST · margen 0.74 · Ruta B · SIN_VOCABULARIO_CONOCIDO, PROBABILIDAD_BAJA, CLASE_UNKNOWN_PREDICHA | Sí |
| 5. Tema mixto (pedimento + solicitud de vacaciones) | Ruta B | UNKNOWN_OR_OUT_OF_DOMAIN (47%) · 2.ª PEDIMENTO · margen 0.08 · Ruta B · PROBABILIDAD_BAJA, MARGEN_BAJO, CLASE_UNKNOWN_PREDICHA | Sí |
| 6. Muy corto | Ruta B con TEXTO_DEMASIADO_CORTO | UNKNOWN_OR_OUT_OF_DOMAIN (46%) · 2.ª PEDIMENTO · margen 0.14 · Ruta B · TEXTO_DEMASIADO_CORTO, SIN_VOCABULARIO_CONOCIDO, PROBABILIDAD_BAJA, MARGEN_BAJO, CLASE_UNKNOWN_PREDICHA | Sí |
| 7. Sin vocabulario conocido | Ruta B con SIN_VOCABULARIO_CONOCIDO | UNKNOWN_OR_OUT_OF_DOMAIN (65%) · 2.ª PACKING_LIST · margen 0.54 · Ruta B · SIN_VOCABULARIO_CONOCIDO, PROBABILIDAD_BAJA, CLASE_UNKNOWN_PREDICHA | Sí |
| 8. Casi duplicado de plantilla conocida (P01-V01 con otros números) | Top-1 = PEDIMENTO | PEDIMENTO (96%) · 2.ª CARTA_PORTE · margen 0.95 · Ruta A | Sí |
| 9. Texto dañado (CP01-V02 con O→0, l→1, sin saltos: «CARTA P0RTE») | Nunca Ruta A con clase equivocada (correcto o Ruta B) | CARTA_PORTE (78%) · 2.ª UNKNOWN_OR_OUT_OF_DOMAIN · margen 0.70 · Ruta B · PROBABILIDAD_BAJA | Sí |
| 10. Plantilla nueva de clase conocida (22 familias, una a la vez) | 0 documentos en Ruta A con clase equivocada | 2 en Ruta A equivocados (WAYBILL_MINIMAL_BI, CARTA_PORTE_INTL_BI); exactitud media 0.79 | **No** |

**Casos que cumplen: 14 de 15.**
