# AutoKnowledge · Clasificación de documentos aduaneros (Fase 1)

> **Dataset sintético, métricas no representan desempeño en producción.** Esta versión se entrenó y evaluó solo
> con 110 documentos sintéticos generados a partir de 22 familias de plantilla.

Clasifica el **tipo** de un documento aduanero o logístico con **TF-IDF + Regresión Logística**, el mismo algoritmo
del prototipo anterior. Para cada documento calcula la probabilidad y el margen frente a la segunda clase. Solo
lo archiva automáticamente (Ruta A) si cumple **todas** las reglas; si no, lo manda a revisión humana (Ruta B) y
lista los motivos. Guarda cada predicción con las versiones de dataset, catálogo, preprocesamiento, vectorizador,
modelo y umbral. Las correcciones aprobadas alimentan un reentrenamiento con compuerta.

**Lo que no hace:** no valida el contenido, no clasifica fracciones arancelarias, no autoriza despachos, no emite
conclusiones legales, no hace OCR ni lee PDF, y no usa LLM, embeddings ni RAG.

## Catálogo de etiquetas

[data/customs_v1/label_catalog.json](data/customs_v1/label_catalog.json) (versionado) · guía: [docs/guia_etiquetado.md](docs/guia_etiquetado.md)

| Clase | Estado |
|---|---|
| `PEDIMENTO`, `COMMERCIAL_INVOICE`, `PACKING_LIST`, `BILL_OF_LADING_OR_WAYBILL`, `CARTA_PORTE` | ACTIVE (15 ejemplos c/u) |
| `UNKNOWN_OR_OUT_OF_DOMAIN` | ACTIVE (35 ejemplos); **nunca** se archiva automáticamente |
| `INVENTORY_REPORT`, `WAREHOUSE_RECEIPT`, `PERMIT_OR_CERTIFICATE`, `PROOF_OF_DELIVERY` | POSTPONED (0 ejemplos) |

## Ejecutar

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

La primera ejecución entrena el modelo base, lo guarda en `models/` y lo activa. La base SQLite
(`data/autoknowledge.db`) se crea o se migra sola. Si ya existía la base del prototipo de oficina, sus tablas y
datos se conservan.

| Pestaña | Función |
|---|---|
| Clasificar | Subir `.txt` o pegar texto → top-1, top-2, margen, ruta, motivos de revisión, versiones y documentos similares. |
| Bandeja de revisión | Confirmar, elegir otra categoría, marcar UNKNOWN o proponer una categoría nueva, con motivo y justificación. |
| Repositorio | Dataset y documentos clasificados; búsqueda por similitud coseno. |
| Grafo | Documento · Tipo · Término clave. |
| Métricas y modelos | Resumen de la evaluación agrupada, aprobación de correcciones, versión candidata, comparación en el holdout fijo, activación y rollback. |

## Reglas de ruteo y umbral elegido

Todos los valores están en `ConfigRuteo` ([src/model.py](src/model.py)); `ThresholdVersion` se deriva de ellos.

| Regla (Ruta A exige todas) | Valor | Cómo se eligió |
|---|---|---|
| Probabilidad top-1 ≥ umbral | **0.80** | Barrido 0.40–0.95: único rango con 0 falsos positivos críticos en 5 repeticiones |
| Margen top-1 − top-2 ≥ | 0.30 | No cambia el resultado con umbral ≥ 0.55; se toma el valor más conservador del empate |
| P(UNKNOWN) < | 0.10 | Igual que el margen |
| Tokens tras limpieza ≥ | 8 | Muy por debajo del documento más corto del dataset (17 tokens); detecta fragmentos |
| Tokens en vocabulario ≥ / cobertura ≥ | 5 / 50 % | Por debajo del mínimo de documentos aduaneros de familias no vistas (19 tokens / 63 %) |
| Clase predicha ≠ UNKNOWN | — | Regla del roadmap |

**Consecuencia:** con estos datos solo ~6 % de los documentos pasa a Ruta A. Con el umbral inicial de 0.70 pasaría
24 %, pero con 13 errores de alta confianza en 550 predicciones: 11 entre CARTA_PORTE y BILL_OF_LADING_OR_WAYBILL y
2 de PACKING_LIST como COMMERCIAL_INVOICE. Detalle y tablas completas en [docs/metricas_aduanas.md](docs/metricas_aduanas.md).

## Evaluación (resumen; ver advertencia)

Validación agrupada por `template_group` (`StratifiedGroupKFold(3)` × 5 semillas, sin fuga de plantillas):
F1 macro 0.77 ± 0.02 entre repeticiones y **0.47–0.94 entre pliegues**; recall de UNKNOWN 0.86–1.00. Con split
aleatorio (inválido, solo como contraste) el F1 sería 1.00, lo que muestra cuánto infla la fuga de plantillas.

```bash
python generar_metricas.py           # regenera docs/metricas_aduanas.md y .json (~15 s)
python -m tests.casos_prueba         # regenera docs/resultados_escenarios.md
```

## Pruebas

```bash
pip install -r requirements-dev.txt
python -m pytest -q                  # 64 pruebas + 1 xfail estricto (limitación conocida)
```

## Estructura

```
app.py                         interfaz Streamlit
src/nlp.py                     normalización (sin cambios respecto al prototipo)
src/datos_aduanas.py           cargador validado, catálogo, holdout fijo
src/model.py                   entrenamiento, ConfigRuteo, predicción y ruteo, similares
src/evaluacion_aduanas.py      evaluación agrupada, barrido, calibración, dejar una familia fuera
src/versiones.py               versiones derivadas por hash
src/registro_modelos.py        versiones de modelo en models/ y puntero al activo
src/reentrenamiento.py         modelo base, candidato y compuerta
src/db.py                      SQLite con migraciones y auditoría
src/grafo.py                   grafo pyvis
data/customs_v1/               dataset sintético v1, metadata, catálogo, procedencia del generador
data/legacy/                   dataset de oficina anterior (no lo usa ningún código)
docs/                          métricas, guía de etiquetado, arquitectura, escenarios; docs/legacy/ = prototipo anterior
generar_metricas.py            regenera las métricas
```

## Limitaciones conocidas

- **Solo datos sintéticos.** Ninguna métrica representa desempeño con documentos reales.
- **3 familias de plantilla por clase** (15 documentos), por debajo del mínimo de 30 ejemplos representativos del
  roadmap. Los resultados por pliegue varían de 0.47 a 0.94 en F1 macro.
- **5 de 9 clases objetivo.** Inventario, recibo de almacén, permiso/certificado y prueba de entrega están pospuestas;
  hoy caen en UNKNOWN.
- **Plantillas nuevas fallan con alta confianza.** Al dejar fuera una familia, WAYBILL_MINIMAL_BI y
  CARTA_PORTE_INTL_BI se confunden entre sí y llegan a Ruta A incluso con umbral 0.80. Ningún umbral garantiza
  0 errores ante formatos no vistos.
- **Probabilidades no calibradas.** El modelo es subconfiado (ECE ≈ 0.17); la calibración sigmoide empeoró con
  tan pocos datos. La probabilidad no es una garantía.
- **Idioma confundido con la clase:** PEDIMENTO es 100 % español, PACKING_LIST y BILL_OF_LADING_OR_WAYBILL no
  tienen ejemplos en español y CARTA_PORTE no tiene en inglés. Un pedimento en inglés o una lista de empaque en
  español nunca se ha visto; los documentos bilingües tienen la peor exactitud (0.69).
- **Frontera de etiqueta ambigua:** guías sintéticas tituladas «CARTA DE PORTE INTERNA» están etiquetadas como
  BILL_OF_LADING_OR_WAYBILL.
- **Sin OCR ni PDF**; solo texto ya extraído en UTF-8.
- El modelo de la app se entrena sin el holdout fijo (80 de 110 documentos) y no ha visto ninguna Carta Porte bilingüe.
- Sin control de acceso: el nombre del revisor es texto libre.
