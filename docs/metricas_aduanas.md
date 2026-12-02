# Métricas del clasificador aduanero (Fase 1)

> **⚠️ Dataset sintético, métricas no representan desempeño en producción. 110 documentos generados a partir de 22 familias de plantilla (3 por clase de documento); las variaciones dentro de una familia solo cambian números y pocas palabras.**
>
> Ninguna cifra de este documento debe citarse como desempeño esperado con documentos reales.

Generado por `python generar_metricas.py` (no editar a mano). Datos crudos: [metricas_aduanas.json](metricas_aduanas.json).

Versiones: `DatasetVersion=customs_v1-52fe4ac39c`, `LabelCatalogVersion=catalogo-aduanas-1.0.0-b2edcb16f1`, `PreprocessingVersion=prep-7954e41a8d`, `ThresholdVersion=umbral-80cc8e59b2`. Entorno: Python 3.12.3, scikit-learn 1.9.1, generado 2026-12-01T20:09:11.

## 1. Datos y método

- 110 documentos sintéticos, 22 familias de plantilla (5 variaciones casi idénticas cada una), clases: UNKNOWN_OR_OUT_OF_DOMAIN 35, PEDIMENTO 15, COMMERCIAL_INVOICE 15, PACKING_LIST 15, BILL_OF_LADING_OR_WAYBILL 15, CARTA_PORTE 15.
- Modelo: `TfidfVectorizer(preprocessor=normalizar, {'ngram_range': (1, 1), 'sublinear_tf': True})` + `LogisticRegression({'C': 20, 'max_iter': 2000})`. Mismos hiperparámetros que el prototipo; no se re-ajustaron (ver §8).
- **Evaluación agrupada:** `StratifiedGroupKFold(n_splits=3, shuffle=True)` por `template_group`, repetida con 5 semillas [42, 7, 123, 2024, 31337]. En cada pliegue se verifica que ningún grupo esté en entrenamiento y prueba (`asegurar_sin_fuga`, falla con `FugaDePlantilla`). Con 3 familias por clase, cada pliegue entrena con 2 familias de cada clase y prueba con la tercera.

## 2. Resultados agrupados

### Por repetición (cada documento predicho una vez por repetición)

|   semilla |   accuracy |   f1_macro |   f1_weighted |   unknown_precision |   unknown_recall |
|----------:|-----------:|-----------:|--------------:|--------------------:|-----------------:|
|        42 |      0.791 |      0.768 |         0.796 |                   1 |            0.857 |
|         7 |      0.791 |      0.742 |         0.789 |                   1 |            1     |
|       123 |      0.809 |      0.785 |         0.816 |                   1 |            0.914 |
|      2024 |      0.836 |      0.8   |         0.836 |                   1 |            1     |
|     31337 |      0.818 |      0.776 |         0.817 |                   1 |            1     |

Media ± desviación: exactitud 0.809 ± 0.019 · F1 macro 0.774 ± 0.022 · F1 ponderado 0.811 ± 0.019.

### Por pliegue (alta varianza esperada)

|   semilla |   pliegue |   n |   grupos_prueba |   accuracy |   f1_macro |   unknown_recall | clases_sin_entrenar   |
|----------:|----------:|----:|----------------:|-----------:|-----------:|-----------------:|:----------------------|
|         7 |         0 |  40 |               8 |      0.875 |      0.778 |            1     | —                     |
|         7 |         1 |  35 |               7 |      0.629 |      0.466 |            1     | —                     |
|         7 |         2 |  35 |               7 |      0.857 |      0.778 |            1     | —                     |
|        42 |         0 |  40 |               8 |      0.6   |      0.499 |            0.667 | —                     |
|        42 |         1 |  35 |               7 |      0.914 |      0.89  |            1     | —                     |
|        42 |         2 |  35 |               7 |      0.886 |      0.841 |            1     | —                     |
|       123 |         0 |  35 |               7 |      0.857 |      0.778 |            1     | —                     |
|       123 |         1 |  35 |               7 |      0.629 |      0.466 |            1     | —                     |
|       123 |         2 |  40 |               8 |      0.925 |      0.943 |            0.8   | —                     |
|      2024 |         0 |  40 |               8 |      0.775 |      0.619 |            1     | —                     |
|      2024 |         1 |  35 |               7 |      0.857 |      0.778 |            1     | —                     |
|      2024 |         2 |  35 |               7 |      0.886 |      0.841 |            1     | —                     |
|     31337 |         0 |  40 |               8 |      0.775 |      0.619 |            1     | —                     |
|     31337 |         1 |  35 |               7 |      0.829 |      0.739 |            1     | —                     |
|     31337 |         2 |  35 |               7 |      0.857 |      0.778 |            1     | —                     |

F1 macro por pliegue: mín 0.466, máx 0.943, desviación 0.152. El mismo procedimiento pasa de 0.47 a 0.94 según qué familias queden fuera: la cifra agregada esconde mucha dependencia de la plantilla.

### Por clase (semilla 42)

|                           |   precision |   recall |    f1 |   soporte |
|:--------------------------|------------:|---------:|------:|----------:|
| BILL_OF_LADING_OR_WAYBILL |       0.688 |    0.733 | 0.71  |        15 |
| CARTA_PORTE               |       0.714 |    0.667 | 0.69  |        15 |
| COMMERCIAL_INVOICE        |       0.789 |    1     | 0.882 |        15 |
| PACKING_LIST              |       0.526 |    0.667 | 0.588 |        15 |
| PEDIMENTO                 |       0.917 |    0.733 | 0.815 |        15 |
| UNKNOWN_OR_OUT_OF_DOMAIN  |       1     |    0.857 | 0.923 |        35 |

**UNKNOWN_OR_OUT_OF_DOMAIN:** precision 1.000, recall 0.857 (semilla 42). En las 5 repeticiones: recall 0.857–1.000, precision 1.000–1.000.

### Matriz de confusión (semilla 42; filas = real, columnas = predicha)

|                           |   BILL_OF_LADING_OR_WAYBILL |   CARTA_PORTE |   COMMERCIAL_INVOICE |   PACKING_LIST |   PEDIMENTO |   UNKNOWN_OR_OUT_OF_DOMAIN |
|:--------------------------|----------------------------:|--------------:|---------------------:|---------------:|------------:|---------------------------:|
| BILL_OF_LADING_OR_WAYBILL |                          11 |             4 |                    0 |              0 |           0 |                          0 |
| CARTA_PORTE               |                           5 |            10 |                    0 |              0 |           0 |                          0 |
| COMMERCIAL_INVOICE        |                           0 |             0 |                   15 |              0 |           0 |                          0 |
| PACKING_LIST              |                           0 |             0 |                    4 |             10 |           1 |                          0 |
| PEDIMENTO                 |                           0 |             0 |                    0 |              4 |          11 |                          0 |
| UNKNOWN_OR_OUT_OF_DOMAIN  |                           0 |             0 |                    0 |              5 |           0 |                         30 |

### Exactitud por idioma (5 repeticiones)

| idioma   |   n_predicciones |   exactitud |   p1_media |
|:---------|-----------------:|------------:|-----------:|
| BI       |              150 |       0.693 |      0.661 |
| EN       |              200 |       0.825 |      0.59  |
| ES       |              200 |       0.88  |      0.662 |

El idioma está confundido con la clase en este dataset: PEDIMENTO es 100 % ES, CARTA_PORTE no tiene EN, PACKING_LIST y BILL_OF_LADING_OR_WAYBILL no tienen ES. Un pedimento en inglés o una lista de empaque en español nunca se ha visto; el modelo puede estar usando el idioma como atajo.

## 3. ¿Resultados demasiado buenos? Controles de fuga

- **Contraste con split aleatorio (inválido a propósito):** StratifiedKFold sin grupos da exactitud 1.000 y F1 macro 1.000, frente a 0.774 agrupado. Esa diferencia es la inflación que produce dejar variaciones de la misma plantilla en ambos lados.
- **Marcas sintéticas:** el aviso «SYNTHETIC - NOT VALID FOR COMMERCIAL, TAX, TRANSPORT, OR CUSTOMS USE» aparece en 9 de 15 familias aduaneras y en ninguna fuera de dominio. Re-evaluado quitando esas marcas (`quitar_marcas_sinteticas`, solo para este análisis):

|   semilla |   accuracy |   f1_macro |   unknown_recall |
|----------:|-----------:|-----------:|-----------------:|
|        42 |      0.855 |      0.821 |            1     |
|         7 |      0.782 |      0.731 |            1     |
|       123 |      0.791 |      0.769 |            0.886 |
|      2024 |      0.836 |      0.8   |            1     |
|     31337 |      0.818 |      0.776 |            1     |

F1 macro medio sin marcas 0.779 vs. 0.774 con marcas: el aviso no es lo que sostiene el resultado. No hay un 100 % que investigar; el resultado agrupado es mediocre y muy variable, lo cual es coherente con tener 2 familias de entrenamiento por clase.

## 4. Dejar una familia de plantilla fuera (plantilla nueva de una clase conocida)

Para cada `template_group`: entrenar con las otras 21 familias y predecir las 5 variaciones de la familia excluida. Ruteo con la configuración por defecto (`umbral-80cc8e59b2`).

| clase                     | template_group          | idioma   | aciertos   |   exactitud | predicciones                                      |   p1_media |   ruta_a |   ruta_a_erronea |
|:--------------------------|:------------------------|:---------|:-----------|------------:|:--------------------------------------------------|-----------:|---------:|-----------------:|
| BILL_OF_LADING_OR_WAYBILL | AWB_AIR_EN              | EN       | 2/5        |         0.4 | CARTA_PORTE×3, BILL_OF_LADING_OR_WAYBILL×2        |      0.294 |        0 |                0 |
| BILL_OF_LADING_OR_WAYBILL | BOL_ROAD_EN             | EN       | 5/5        |         1   | BILL_OF_LADING_OR_WAYBILL×5                       |      0.507 |        0 |                0 |
| BILL_OF_LADING_OR_WAYBILL | WAYBILL_MINIMAL_BI      | BI       | 0/5        |         0   | CARTA_PORTE×5                                     |      0.741 |        1 |                1 |
| CARTA_PORTE               | CARTA_PORTE_DEGRADED_ES | ES       | 5/5        |         1   | CARTA_PORTE×5                                     |      0.682 |        0 |                0 |
| CARTA_PORTE               | CARTA_PORTE_INTL_BI     | BI       | 0/5        |         0   | BILL_OF_LADING_OR_WAYBILL×5                       |      0.782 |        1 |                1 |
| CARTA_PORTE               | CARTA_PORTE_ROAD_ES     | ES       | 5/5        |         1   | CARTA_PORTE×5                                     |      0.726 |        0 |                0 |
| COMMERCIAL_INVOICE        | INVOICE_MX_ES           | ES       | 5/5        |         1   | COMMERCIAL_INVOICE×5                              |      0.505 |        0 |                0 |
| COMMERCIAL_INVOICE        | INVOICE_UNTITLED_BI     | BI       | 5/5        |         1   | COMMERCIAL_INVOICE×5                              |      0.636 |        0 |                0 |
| COMMERCIAL_INVOICE        | INVOICE_US_EN           | EN       | 5/5        |         1   | COMMERCIAL_INVOICE×5                              |      0.467 |        0 |                0 |
| PACKING_LIST              | PACKING_PALLET_BI       | BI       | 5/5        |         1   | PACKING_LIST×5                                    |      0.579 |        0 |                0 |
| PACKING_LIST              | PACKING_STANDARD_EN     | EN       | 0/5        |         0   | COMMERCIAL_INVOICE×4, PEDIMENTO×1                 |      0.428 |        0 |                0 |
| PACKING_LIST              | PACKING_UNTITLED_EN     | EN       | 5/5        |         1   | PACKING_LIST×5                                    |      0.584 |        0 |                0 |
| PEDIMENTO                 | PEDIMENTO_DEGRADED_ES   | ES       | 5/5        |         1   | PEDIMENTO×5                                       |      0.75  |        0 |                0 |
| PEDIMENTO                 | PEDIMENTO_MULTILINE_ES  | ES       | 1/5        |         0.2 | PACKING_LIST×3, PEDIMENTO×1, COMMERCIAL_INVOICE×1 |      0.407 |        0 |                0 |
| PEDIMENTO                 | PEDIMENTO_STANDARD_ES   | ES       | 5/5        |         1   | PEDIMENTO×5                                       |      0.8   |        3 |                0 |
| UNKNOWN_OR_OUT_OF_DOMAIN  | UNKNOWN_CONTRACT_EN     | EN       | 5/5        |         1   | UNKNOWN_OR_OUT_OF_DOMAIN×5                        |      0.867 |        0 |                0 |
| UNKNOWN_OR_OUT_OF_DOMAIN  | UNKNOWN_FINANCE_EN      | EN       | 4/5        |         0.8 | UNKNOWN_OR_OUT_OF_DOMAIN×4, COMMERCIAL_INVOICE×1  |      0.48  |        0 |                0 |
| UNKNOWN_OR_OUT_OF_DOMAIN  | UNKNOWN_HR_ES           | ES       | 5/5        |         1   | UNKNOWN_OR_OUT_OF_DOMAIN×5                        |      0.772 |        0 |                0 |
| UNKNOWN_OR_OUT_OF_DOMAIN  | UNKNOWN_IT_EN           | EN       | 5/5        |         1   | UNKNOWN_OR_OUT_OF_DOMAIN×5                        |      0.692 |        0 |                0 |
| UNKNOWN_OR_OUT_OF_DOMAIN  | UNKNOWN_MAINTENANCE_ES  | ES       | 5/5        |         1   | UNKNOWN_OR_OUT_OF_DOMAIN×5                        |      0.344 |        0 |                0 |
| UNKNOWN_OR_OUT_OF_DOMAIN  | UNKNOWN_MEETING_BI      | BI       | 5/5        |         1   | UNKNOWN_OR_OUT_OF_DOMAIN×5                        |      0.694 |        0 |                0 |
| UNKNOWN_OR_OUT_OF_DOMAIN  | UNKNOWN_QUOTE_BI        | BI       | 5/5        |         1   | UNKNOWN_OR_OUT_OF_DOMAIN×5                        |      0.729 |        0 |                0 |

Familias con 0/5 aciertos: WAYBILL_MINIMAL_BI, CARTA_PORTE_INTL_BI, PACKING_STANDARD_EN. Documentos enviados a Ruta A con clase equivocada: 2 (WAYBILL_MINIMAL_BI, CARTA_PORTE_INTL_BI). Aun con el umbral recomendado, una familia nueva puede producir errores con confianza ≥ umbral: el umbral elegido en §5 no garantiza 0 FP críticos ante plantillas no vistas.

## 5. Barrido de umbral, margen y regla fuera de dominio

Se aplican **todas** las reglas de Ruta A de `model.decidir_ruta` a las predicciones fuera de pliegue de las 5 repeticiones (5 × 110 = 550 predicciones). Parámetros fijos durante el barrido: min_tokens=8, min_tokens_conocidos=5, min_cobertura_vocab=0.5.

- *FP crítico* = documento en Ruta A con clase equivocada. *fp_ood* = documento fuera de dominio archivado como clase aduanera.
- `fp_criticos_total` suma las 5 repeticiones; `fp_criticos_max` es el peor caso de una repetición.

### Por umbral (margen = 0.3, max_p_unknown = 0.1)

|   umbral |   margen |   max_p_unknown |   cobertura_a_media |   cobertura_a_min |   exactitud_a_media |   ruta_b_media |   fp_criticos_total |   fp_criticos_max |   fp_ood_total |
|---------:|---------:|----------------:|--------------------:|------------------:|--------------------:|---------------:|--------------------:|------------------:|---------------:|
|     0.4  |      0.3 |             0.1 |               0.404 |             0.355 |               0.774 |           65.6 |                  51 |                15 |              0 |
|     0.45 |      0.3 |             0.1 |               0.404 |             0.355 |               0.774 |           65.6 |                  51 |                15 |              0 |
|     0.5  |      0.3 |             0.1 |               0.396 |             0.345 |               0.774 |           66.4 |                  50 |                14 |              0 |
|     0.55 |      0.3 |             0.1 |               0.376 |             0.318 |               0.791 |           68.6 |                  44 |                12 |              0 |
|     0.6  |      0.3 |             0.1 |               0.34  |             0.282 |               0.813 |           72.6 |                  36 |                11 |              0 |
|     0.65 |      0.3 |             0.1 |               0.309 |             0.255 |               0.835 |           76   |                  29 |                 9 |              0 |
|     0.7  |      0.3 |             0.1 |               0.244 |             0.191 |               0.916 |           83.2 |                  13 |                 6 |              0 |
|     0.75 |      0.3 |             0.1 |               0.158 |             0.118 |               0.985 |           92.6 |                   2 |                 2 |              0 |
|     0.8  |      0.3 |             0.1 |               0.062 |             0.027 |               1     |          103.2 |                   0 |                 0 |              0 |
|     0.85 |      0.3 |             0.1 |               0.016 |             0     |               1     |          108.2 |                   0 |                 0 |              0 |
|     0.9  |      0.3 |             0.1 |               0.004 |             0     |               1     |          109.6 |                   0 |                 0 |              0 |
|     0.95 |      0.3 |             0.1 |               0     |             0     |             nan     |          110   |                   0 |                 0 |              0 |

### Efecto del margen

|   umbral |   margen |   max_p_unknown |   cobertura_a_media |   cobertura_a_min |   exactitud_a_media |   ruta_b_media |   fp_criticos_total |   fp_criticos_max |   fp_ood_total |
|---------:|---------:|----------------:|--------------------:|------------------:|--------------------:|---------------:|--------------------:|------------------:|---------------:|
|     0.6  |     0    |             0.1 |               0.34  |             0.282 |               0.813 |           72.6 |                  36 |                11 |              0 |
|     0.6  |     0.05 |             0.1 |               0.34  |             0.282 |               0.813 |           72.6 |                  36 |                11 |              0 |
|     0.6  |     0.1  |             0.1 |               0.34  |             0.282 |               0.813 |           72.6 |                  36 |                11 |              0 |
|     0.6  |     0.15 |             0.1 |               0.34  |             0.282 |               0.813 |           72.6 |                  36 |                11 |              0 |
|     0.6  |     0.2  |             0.1 |               0.34  |             0.282 |               0.813 |           72.6 |                  36 |                11 |              0 |
|     0.6  |     0.3  |             0.1 |               0.34  |             0.282 |               0.813 |           72.6 |                  36 |                11 |              0 |
|     0.7  |     0    |             0.1 |               0.244 |             0.191 |               0.916 |           83.2 |                  13 |                 6 |              0 |
|     0.7  |     0.05 |             0.1 |               0.244 |             0.191 |               0.916 |           83.2 |                  13 |                 6 |              0 |
|     0.7  |     0.1  |             0.1 |               0.244 |             0.191 |               0.916 |           83.2 |                  13 |                 6 |              0 |
|     0.7  |     0.15 |             0.1 |               0.244 |             0.191 |               0.916 |           83.2 |                  13 |                 6 |              0 |
|     0.7  |     0.2  |             0.1 |               0.244 |             0.191 |               0.916 |           83.2 |                  13 |                 6 |              0 |
|     0.7  |     0.3  |             0.1 |               0.244 |             0.191 |               0.916 |           83.2 |                  13 |                 6 |              0 |
|     0.75 |     0    |             0.1 |               0.158 |             0.118 |               0.985 |           92.6 |                   2 |                 2 |              0 |
|     0.75 |     0.05 |             0.1 |               0.158 |             0.118 |               0.985 |           92.6 |                   2 |                 2 |              0 |
|     0.75 |     0.1  |             0.1 |               0.158 |             0.118 |               0.985 |           92.6 |                   2 |                 2 |              0 |
|     0.75 |     0.15 |             0.1 |               0.158 |             0.118 |               0.985 |           92.6 |                   2 |                 2 |              0 |
|     0.75 |     0.2  |             0.1 |               0.158 |             0.118 |               0.985 |           92.6 |                   2 |                 2 |              0 |
|     0.75 |     0.3  |             0.1 |               0.158 |             0.118 |               0.985 |           92.6 |                   2 |                 2 |              0 |
|     0.8  |     0    |             0.1 |               0.062 |             0.027 |               1     |          103.2 |                   0 |                 0 |              0 |
|     0.8  |     0.05 |             0.1 |               0.062 |             0.027 |               1     |          103.2 |                   0 |                 0 |              0 |
|     0.8  |     0.1  |             0.1 |               0.062 |             0.027 |               1     |          103.2 |                   0 |                 0 |              0 |
|     0.8  |     0.15 |             0.1 |               0.062 |             0.027 |               1     |          103.2 |                   0 |                 0 |              0 |
|     0.8  |     0.2  |             0.1 |               0.062 |             0.027 |               1     |          103.2 |                   0 |                 0 |              0 |
|     0.8  |     0.3  |             0.1 |               0.062 |             0.027 |               1     |          103.2 |                   0 |                 0 |              0 |

### Efecto de la regla fuera de dominio (max_p_unknown; 1.01 = desactivada)

|   umbral |   margen |   max_p_unknown |   cobertura_a_media |   cobertura_a_min |   exactitud_a_media |   ruta_b_media |   fp_criticos_total |   fp_criticos_max |   fp_ood_total |
|---------:|---------:|----------------:|--------------------:|------------------:|--------------------:|---------------:|--------------------:|------------------:|---------------:|
|      0.4 |        0 |            0.1  |               0.505 |             0.491 |               0.727 |           54.4 |                  76 |                18 |              0 |
|      0.4 |        0 |            0.15 |               0.6   |             0.564 |               0.756 |           44   |                  81 |                18 |              0 |
|      0.4 |        0 |            0.2  |               0.64  |             0.6   |               0.771 |           39.6 |                  81 |                18 |              0 |
|      0.4 |        0 |            0.3  |               0.644 |             0.6   |               0.772 |           39.2 |                  81 |                18 |              0 |
|      0.4 |        0 |            1.01 |               0.649 |             0.6   |               0.766 |           38.6 |                  84 |                21 |              3 |
|      0.5 |        0 |            0.1  |               0.447 |             0.409 |               0.77  |           60.8 |                  57 |                15 |              0 |
|      0.5 |        0 |            0.15 |               0.54  |             0.482 |               0.796 |           50.6 |                  61 |                15 |              0 |
|      0.5 |        0 |            0.2  |               0.576 |             0.518 |               0.809 |           46.6 |                  61 |                15 |              0 |
|      0.5 |        0 |            0.3  |               0.58  |             0.518 |               0.81  |           46.2 |                  61 |                15 |              0 |
|      0.5 |        0 |            1.01 |               0.58  |             0.518 |               0.81  |           46.2 |                  61 |                15 |              0 |
|      0.7 |        0 |            0.1  |               0.244 |             0.191 |               0.916 |           83.2 |                  13 |                 6 |              0 |
|      0.7 |        0 |            0.15 |               0.26  |             0.209 |               0.921 |           81.4 |                  13 |                 6 |              0 |
|      0.7 |        0 |            0.2  |               0.26  |             0.209 |               0.921 |           81.4 |                  13 |                 6 |              0 |
|      0.7 |        0 |            0.3  |               0.26  |             0.209 |               0.921 |           81.4 |                  13 |                 6 |              0 |
|      0.7 |        0 |            1.01 |               0.26  |             0.209 |               0.921 |           81.4 |                  13 |                 6 |              0 |

### Falsos positivos críticos por par de clases

Con umbral 0.70 (valor inicial del roadmap):

| real                      | pred                      |   n | grupos              |   p1_media |
|:--------------------------|:--------------------------|----:|:--------------------|-----------:|
| BILL_OF_LADING_OR_WAYBILL | CARTA_PORTE               |   9 | WAYBILL_MINIMAL_BI  |      0.737 |
| CARTA_PORTE               | BILL_OF_LADING_OR_WAYBILL |   2 | CARTA_PORTE_INTL_BI |      0.733 |
| PACKING_LIST              | COMMERCIAL_INVOICE        |   2 | PACKING_STANDARD_EN |      0.742 |

Con umbral 0.75:

| real                      | pred                      |   n | grupos              |   p1_media |
|:--------------------------|:--------------------------|----:|:--------------------|-----------:|
| BILL_OF_LADING_OR_WAYBILL | CARTA_PORTE               |   1 | WAYBILL_MINIMAL_BI  |      0.756 |
| CARTA_PORTE               | BILL_OF_LADING_OR_WAYBILL |   1 | CARTA_PORTE_INTL_BI |      0.751 |

### Recomendación

Regla de decisión (`evaluacion_aduanas.recomendar`): 0 FP críticos en las 5 repeticiones; entre las 120 combinaciones que la cumplen, la mayor cobertura media de Ruta A; empates a favor de la opción más conservadora. La tolerancia de 0 FP críticos es un supuesto técnico: el negocio debe aprobar la tolerancia real.

**Recomendado: umbral 0.80, margen mínimo 0.30, max_p_unknown 0.10** → cobertura de Ruta A media 6.2% (mínimo 2.7%), exactitud en Ruta A 100.0%, 103.2 de 110 documentos a revisión humana.

`CONFIG_DEFECTO` en `src/model.py` coincide con esta recomendación.

Lectura honesta: la mayoría de los errores con alta confianza (tablas de arriba) son la frontera CARTA_PORTE ↔ BILL_OF_LADING_OR_WAYBILL (familias bilingües con vocabulario de transporte compartido; una de ellas se titula «CARTA DE PORTE INTERNA» y está etiquetada como guía). y, en menor medida, PACKING_LIST → COMMERCIAL_INVOICE. Esos errores ocurren con probabilidad 0.7–0.8 y margen amplio, por lo que **ni el margen ni la regla fuera de dominio los detienen**; solo un umbral alto lo hace, a costa de automatizar muy poco. Con estos datos la Ruta A es casi simbólica: el sistema funciona en la práctica como un asistente de clasificación para revisión humana. El margen y max_p_unknown no cambian el resultado con umbral ≥ 0.55; se fijan en el valor más conservador del empate por si el umbral se baja desde la interfaz.

### Reglas de vocabulario y longitud (cómo se fijaron)

Distribución en las predicciones fuera de pliegue (cobertura = fracción de tokens normalizados presentes en el vocabulario del modelo que hizo la predicción):

| real                      |   ('cobertura', 'min') |   ('cobertura', 'median') |   ('tokens_conocidos', 'min') |   ('tokens_conocidos', 'median') |   ('n_tokens', 'min') |   ('n_tokens', 'median') |
|:--------------------------|-----------------------:|--------------------------:|------------------------------:|---------------------------------:|----------------------:|-------------------------:|
| BILL_OF_LADING_OR_WAYBILL |                   0.65 |                      0.76 |                            34 |                               38 |                    41 |                       50 |
| CARTA_PORTE               |                   0.79 |                      0.88 |                            27 |                               44 |                    33 |                       49 |
| COMMERCIAL_INVOICE        |                   0.7  |                      0.85 |                            30 |                               44 |                    41 |                       50 |
| PACKING_LIST              |                   0.63 |                      0.77 |                            19 |                               30 |                    29 |                       39 |
| PEDIMENTO                 |                   0.78 |                      0.84 |                            25 |                               40 |                    32 |                       42 |
| UNKNOWN_OR_OUT_OF_DOMAIN  |                   0.2  |                      0.41 |                             4 |                                7 |                    17 |                       20 |

`min_cobertura_vocab=0.5` y `min_tokens_conocidos=5` quedan por debajo del mínimo observado en documentos aduaneros de familias no vistas, para no bloquear documentos conocidos; los documentos fuera de dominio suelen caer por debajo. `min_tokens=8` (tras quitar stopwords y tokens de 1–2 letras) está muy por debajo del documento más corto del dataset y sirve para fragmentos o extracciones fallidas. Advertencia: la cobertura de documentos aduaneros está inflada por nombres de empresa, códigos de producto y lugares que se repiten entre familias sintéticas.

## 6. Calibración

Tabla de confiabilidad (5 repeticiones, confianza top-1 vs. exactitud observada). ECE = 0.173.

|            |   n |   confianza_media |   exactitud |   brecha |
|:-----------|----:|------------------:|------------:|---------:|
| [0.0, 0.4) |  41 |             0.348 |       0.488 |   -0.14  |
| [0.4, 0.5) |  65 |             0.459 |       0.646 |   -0.187 |
| [0.5, 0.6) |  98 |             0.548 |       0.745 |   -0.197 |
| [0.6, 0.7) | 140 |             0.655 |       0.836 |   -0.181 |
| [0.7, 0.8) | 147 |             0.748 |       0.912 |   -0.163 |
| [0.8, 0.9) |  52 |             0.839 |       1     |   -0.161 |
| [0.9, 1.0) |   7 |             0.913 |       1     |   -0.087 |

Brecha negativa = el modelo es **subconfiado** (acierta más de lo que su probabilidad indica) en casi todos los intervalos; la probabilidad no es una garantía calibrada en ningún sentido.

**Comparación opcional con `CalibratedClassifierCV`** (sigmoid, cv interno = StratifiedGroupKFold(2) por template_group; semilla 42). Cada calibrador interno ve solo ~1 familia por clase; el resultado es muy inestable.

|                  |   sin_calibrar |   calibrado |
|:-----------------|---------------:|------------:|
| accuracy         |          0.791 |       0.773 |
| ece              |          0.244 |       0.296 |
| log_loss         |          0.73  |       0.835 |
| brier_multiclase |          0.341 |       0.412 |
| p1_media         |          0.594 |       0.551 |

La calibración sigmoide no mejora (ECE, log-loss y Brier empeoran): con ~5 documentos por clase en cada calibrador interno no hay datos para calibrar. **No se usa en producción.**

## 7. Holdout fijo (modelo base de la aplicación)

Grupos del holdout fijo (fijados antes de ver resultados: 2.ª familia de cada clase + 2 fuera de dominio): PEDIMENTO_MULTILINE_ES, INVOICE_MX_ES, PACKING_PALLET_BI, AWB_AIR_EN, CARTA_PORTE_INTL_BI, UNKNOWN_MEETING_BI, UNKNOWN_QUOTE_BI. El modelo de la app se entrena con los otros 15 grupos y este holdout es la referencia de la compuerta de reentrenamiento.

Exactitud 0.743 · F1 macro 0.619 · UNKNOWN recall 1.000 · Ruta A 0/35 · FP críticos 0. Nota: CARTA_PORTE_INTL_BI está en el holdout, así que el modelo de la app no ha visto ninguna Carta Porte bilingüe/internacional y la confunde con guía.

|                           |   precision |   recall |    f1 |   soporte |
|:--------------------------|------------:|---------:|------:|----------:|
| BILL_OF_LADING_OR_WAYBILL |       0.5   |      1   | 0.667 |         5 |
| CARTA_PORTE               |       0     |      0   | 0     |         5 |
| COMMERCIAL_INVOICE        |       1     |      1   | 1     |         5 |
| PACKING_LIST              |       0.556 |      1   | 0.714 |         5 |
| PEDIMENTO                 |       1     |      0.2 | 0.333 |         5 |
| UNKNOWN_OR_OUT_OF_DOMAIN  |       1     |      1   | 1     |        10 |

|                           |   BILL_OF_LADING_OR_WAYBILL |   CARTA_PORTE |   COMMERCIAL_INVOICE |   PACKING_LIST |   PEDIMENTO |   UNKNOWN_OR_OUT_OF_DOMAIN |
|:--------------------------|----------------------------:|--------------:|---------------------:|---------------:|------------:|---------------------------:|
| BILL_OF_LADING_OR_WAYBILL |                           5 |             0 |                    0 |              0 |           0 |                          0 |
| CARTA_PORTE               |                           5 |             0 |                    0 |              0 |           0 |                          0 |
| COMMERCIAL_INVOICE        |                           0 |             0 |                    5 |              0 |           0 |                          0 |
| PACKING_LIST              |                           0 |             0 |                    0 |              5 |           0 |                          0 |
| PEDIMENTO                 |                           0 |             0 |                    0 |              4 |           1 |                          0 |
| UNKNOWN_OR_OUT_OF_DOMAIN  |                           0 |             0 |                    0 |              0 |           0 |                         10 |

## 8. Sensibilidad a C (solo informativa, no se usó para elegir)

|   C |   f1_macro_media |   f1_macro_min |   unknown_recall_media |
|----:|-----------------:|---------------:|-----------------------:|
|   1 |            0.775 |          0.742 |                  1     |
|   5 |            0.778 |          0.742 |                  0.971 |
|  20 |            0.774 |          0.742 |                  0.954 |
| 100 |            0.771 |          0.731 |                  0.949 |

Se mantiene C=20 del prototipo. Elegir C con estas mismas predicciones sería ajustar al conjunto de evaluación.

## 9. Tiempo de predicción

1.20 ms promedio por documento con `model.predecir` (incluye reglas de ruteo), 110 documentos, en la máquina de desarrollo.

## 10. Criterios del roadmap no evaluables con estos datos

| Criterio | Estado | Motivo |
|---|---|---|
| Tasa de corrección tras revisión humana | NOT_EVALUATED | No hay revisiones reales todavía; la app la registra (tabla `revisiones`). |
| Split temporal (entrenar con fechas anteriores) | NOT_EVALUATED | El dataset no tiene fecha de documento. |
| Plantilla nueva de una clase conocida con documentos reales | NOT_EVALUATED | Solo se aproxima con §4 (familias sintéticas). |
| ≥ 30 ejemplos representativos por clase | NO CUMPLE | 15 sintéticos por clase. |
| Clases INVENTORY_REPORT, WAREHOUSE_RECEIPT, PERMIT_OR_CERTIFICATE, PROOF_OF_DELIVERY | POSTPONED | 0 ejemplos. |
| Holdout final separado de validación y entrenamiento | PARCIAL | El holdout fijo (§7) no se usó para elegir umbral, pero sus familias sí participan en la validación cruzada de §2–§5. |

## Reproducir

```bash
python generar_metricas.py      # regenera este archivo y metricas_aduanas.json
```
