# Métricas del clasificador

Dataset: 100 reportes etiquetados (Soporte Técnico: 34, Recursos Humanos: 33, Finanzas: 33).
Método: validación cruzada estratificada de 5 pliegues (semilla 42). Cada reporte se predice con un modelo que no lo vio al entrenar,
por lo que las métricas no están infladas por memorización. Con 100 reportes la variación entre particiones es de aprox. ±0.08 en F1.

**Exactitud: 79.0%** · Precision macro: 0.790 · Recall macro: 0.791 · F1 macro: 0.789

## Precision, Recall y F1 por categoría

|                  |   precision |   recall |    f1 |   soporte |
|:-----------------|------------:|---------:|------:|----------:|
| Finanzas         |       0.806 |    0.879 | 0.841 |        33 |
| Recursos Humanos |       0.758 |    0.758 | 0.758 |        33 |
| Soporte Técnico  |       0.806 |    0.735 | 0.769 |        34 |
| promedio macro   |       0.79  |    0.791 | 0.789 |       100 |

## Matriz de confusión (filas = real, columnas = predicha)

|                  |   Finanzas |   Recursos Humanos |   Soporte Técnico |
|:-----------------|-----------:|-------------------:|------------------:|
| Finanzas         |         29 |                  2 |                 2 |
| Recursos Humanos |          4 |                 25 |                 4 |
| Soporte Técnico  |          3 |                  6 |                25 |

## Umbral de confianza

| Umbral | Archivados solos (Track A) | Exactitud Track A | Exactitud Track B |
|---|---|---|---|
| 50% | 79% | 81% | 71% |
| 60% | 60% | 85% | 70% |
| 70% | 44% | 91% | 70% |
| 80% | 26% | 92% | 74% |

Umbral por defecto en la app: **70%**. La Parte 1 proponía 80 %, pero con solo 100 reportes de entrenamiento
el modelo rara vez supera ese nivel de confianza y solo 26 % de los reportes se archivaría solo. Con 70 % se archivan solos 44 % de los reportes con 91 % de
exactitud, y el resto va a revisión humana. El umbral es ajustable en la barra lateral de la app.