# Arquitectura implementada

```mermaid
flowchart LR
    subgraph Entradas
        A[Reporte nuevo<br/>texto en la interfaz]
        B[(reportes_etiquetados.csv<br/>100 reportes)]
    end
    subgraph Procesamiento
        C[Limpieza y derivación<br/>src/nlp.py]
        D[TF-IDF<br/>scikit-learn]
        E[Regresión Logística<br/>categoría + confianza]
        F{confianza ≥ umbral?}
        G[Similitud coseno<br/>reportes similares]
    end
    subgraph Repositorio
        H[(SQLite<br/>reportes y correcciones)]
    end
    subgraph Salidas
        I[Track A:<br/>archivo automático]
        J[Track B:<br/>bandeja de pendientes]
        K[Búsqueda en el repositorio]
        L[Grafo pyvis]
        M[Métricas y reentrenamiento]
    end
    B --> C
    A --> C --> D --> E --> F
    D --> G
    F -- sí --> I --> H
    F -- no --> J -- "confirma o corrige" --> H
    H --> K
    H --> L
    G --> L
    H -- "reportes validados" --> M --> E
```

| Capa | Herramienta | Archivo |
|---|---|---|
| Interfaz | Streamlit | `app.py` |
| NLP | Limpieza, stopwords en español, derivación ligera | `src/nlp.py` |
| Aprendizaje automático | scikit-learn: TF-IDF + Regresión Logística, validación cruzada | `src/model.py` |
| Recomendación | Similitud coseno sobre los vectores TF-IDF | `src/model.py` |
| Repositorio | SQLite | `src/db.py` |
| Grafo | pyvis | `src/grafo.py` |

## Cambios respecto al diseño de la Parte 1

| Parte 1 | Implementado | Motivo |
|---|---|---|
| FastAPI + Streamlit | Solo Streamlit | Un backend separado no aporta valor en un prototipo de un solo usuario. |
| PostgreSQL | SQLite | Sin servidor; se despliega junto a la app. |
| spaCy o NLTK | Limpieza propia con stopwords en español | Sin descargas de modelos; el desempeño es equivalente con textos tan cortos. |
| Umbral de 80 % | 70 % (ajustable) | Calibrado con validación cruzada; ver `docs/metricas.md`. |
| Reportes con pedidos, unidades e incidencias | Reportes de Recursos Humanos, Finanzas y Soporte Técnico | Es el dataset etiquetado disponible. |
| Grafo de 12 nodos | Reporte, Categoría, Término clave | El dataset no contiene pedidos, clientes ni unidades. |
