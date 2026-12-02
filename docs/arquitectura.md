# Arquitectura implementada (Fase 1 · clasificación aduanera)

El algoritmo es el mismo del prototipo de oficina. Cambian los datos, la salida y las reglas de ruteo.

```mermaid
flowchart LR
    subgraph Entradas
        A[Documento nuevo<br/>.txt o texto pegado]
        B[(data/customs_v1<br/>110 documentos sintéticos<br/>+ label_catalog.json)]
    end
    subgraph Procesamiento
        C[Normalización<br/>src/nlp.py]
        D[TF-IDF]
        E[Regresión Logística<br/>top-1, top-2, margen]
        F{¿Pasan TODAS las reglas?<br/>probabilidad, margen, longitud,<br/>vocabulario, fuera de dominio,<br/>no UNKNOWN}
        G[Similitud coseno<br/>solo evidencia de apoyo]
    end
    subgraph Persistencia
        H[(SQLite: predicciones<br/>y revisiones con versiones)]
        R[(models/: versiones<br/>+ ACTIVO.json)]
    end
    subgraph Salidas
        I[Ruta A:<br/>archivo automático]
        J[Ruta B:<br/>bandeja con motivos]
        K[Aprobación para<br/>reentrenamiento]
        L[Candidato vs. activo<br/>en holdout fijo]
    end
    B -- "modelo base (sin holdout fijo)" --> R
    R --> E
    A --> C --> D --> E --> F
    D --> G
    F -- sí --> I --> H
    F -- no --> J -- "confirmar / corregir / UNKNOWN / nueva categoría" --> H
    H --> K --> L -- "activar (explícito)" --> R
```

| Capa | Herramienta | Archivo |
|---|---|---|
| Interfaz | Streamlit | `app.py` |
| Datos y catálogo | pandas, JSON versionado | `src/datos_aduanas.py`, `data/customs_v1/label_catalog.json` |
| NLP | Limpieza, stopwords en español, derivación ligera (sin cambios) | `src/nlp.py` |
| Clasificación y ruteo | scikit-learn: TF-IDF + Regresión Logística; `ConfigRuteo` | `src/model.py` |
| Evaluación | Validación agrupada por `template_group`, barrido de umbral | `src/evaluacion_aduanas.py`, `generar_metricas.py` |
| Versiones | Hash de contenido | `src/versiones.py`, `src/registro_modelos.py` |
| Auditoría | SQLite con migraciones (`PRAGMA user_version`) | `src/db.py` |
| Reentrenamiento | Compuerta en holdout fijo | `src/reentrenamiento.py` |
| Grafo | pyvis | `src/grafo.py` |

## Versiones que acompañan cada predicción

| Campo | Cómo se deriva |
|---|---|
| `DatasetVersion` | hash de `metadata.csv` + todos los `.txt` (`+corr-<hash>` si incluye correcciones) |
| `LabelCatalogVersion` | `catalog_version` declarado + hash del archivo |
| `PreprocessingVersion` | hash de `src/nlp.py` |
| `VectorizerVersion` | hash de parámetros, vocabulario e IDF del TF-IDF |
| `ModelVersion` | hash de coeficientes, clases, parámetros y vectorizador |
| `ThresholdVersion` | hash de los valores de `ConfigRuteo` |

## Esquema SQLite

- v1 (prototipo): `reportes`, `correcciones`. Se conservan con sus datos; la app ya no las usa.
- v2: `predicciones` (todos los campos de auditoría del roadmap + `RouteReasons`, `Top2Class`, `TextHash`) y
  `revisiones` (revisor, fecha, acción, predicción y probabilidad originales, decisión final, motivo, notas,
  versión del modelo, `ApprovedForRetraining` = 0 por defecto, quién y cuándo aprobó).

## Decisiones de esta versión

| Tema | Decisión | Motivo |
|---|---|---|
| Algoritmo | Sin cambios (TF-IDF + LR, C=20) | Restricción del roadmap; la sensibilidad a C es plana (ver métricas §8). |
| Umbral | 0.80 (antes 0.70) | Único valor del barrido con 0 FP críticos en 5 repeticiones. |
| Modelo de la app | Entrenado sin el holdout fijo (80 docs) | Para que la compuerta compare activo y candidato en datos no vistos. |
| Catálogo | JSON (no YAML) | Evita agregar PyYAML como dependencia. |
| Calibración | No se usa | `CalibratedClassifierCV` empeoró ECE, log-loss y Brier con estos datos. |
| Modelos en disco | `models/` (ignorada por git) | Artefactos de ejecución; se regeneran al iniciar si no existen. |
