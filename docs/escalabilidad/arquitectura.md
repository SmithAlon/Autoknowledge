# Arquitectura

## Actual (implementada)

```mermaid
flowchart LR
    U[Persona usuaria] --> APP
    subgraph Servidor["Proceso de Streamlit"]
        APP[app.py]
        M[Modelo en memoria<br/>uno por sesión]
        APP <--> M
    end
    CSV[(data/customs_v1 + models/)] -- modelo activo, similares y grafo --> APP
    APP <--> DB[(SQLite<br/>autoknowledge.db)]
```

La descripción detallada está en [../arquitectura.md](../arquitectura.md).

## Propuesta (fases 1 a 3)

```mermaid
flowchart TB
    U[Personas usuarias]
    subgraph GH["GitHub"]
        REPO[Repositorio<br/>rama main]
        CI[Actions: pruebas]
    end
    subgraph SC["Streamlit Community Cloud"]
        UI[Interfaz<br/>app.py]
        ML[Servicio de modelo<br/>src/model.py + src/nlp.py<br/>compartido entre sesiones]
        REPOSITORIO[Capa de datos<br/>src/db.py]
        UI --> ML
        UI --> REPOSITORIO
        ML --> REPOSITORIO
    end
    subgraph SB["Supabase"]
        PG[(PostgreSQL<br/>reportes, correcciones, modelos)]
        ST[(Storage privado<br/>bucket modelos, opcional)]
    end
    U -- HTTPS --> UI
    REPO --> CI
    REPO -- despliegue --> SC
    REPOSITORIO -- session pooler, TLS --> PG
    ML -. guarda y carga versiones .-> ST
```

### Responsabilidades

| Componente | Responsabilidad | No debe |
|---|---|---|
| `app.py` | Mostrar pantallas y recoger decisiones humanas | Ejecutar SQL ni entrenar en cada sesión |
| `src/model.py` | Entrenar, evaluar, predecir y recomendar | Saber dónde se guardan los datos |
| `src/db.py` | Único punto de acceso a la base (SQLite o PostgreSQL) | Contener lógica del modelo |
| PostgreSQL | Fuente de verdad de reportes y correcciones | Guardar credenciales de la app |
| Storage | Archivos de modelo versionados | Ser público |

## Flujo de clasificación

```mermaid
sequenceDiagram
    actor U as Persona usuaria
    participant A as app.py
    participant M as Modelo
    participant D as PostgreSQL
    U->>A: Envía el texto del reporte
    A->>M: predecir(texto, umbral)
    M-->>A: categoría y confianza
    alt confianza mayor o igual al umbral
        A->>D: Guarda con estado automatico
    else confianza menor al umbral
        A->>D: Guarda con estado pendiente
        U->>A: Confirma o corrige
        A->>D: Transacción: corrección y estado validado
    end
    A-->>U: Resultado y reportes similares
```

## Flujo de reentrenamiento

```mermaid
flowchart LR
    A[Reportes validados] --> B[Entrenar]
    B --> C[Evaluar con<br/>validación cruzada]
    C --> D{¿F1 macro igual o mejor<br/>que el modelo activo?}
    D -- sí --> E[Activar nueva versión<br/>para todas las sesiones]
    D -- no --> F[Conservar el modelo actual<br/>e informar]
    E -.-> G[(Opcional: archivo en Storage<br/>y fila en modelos)]
```

La comparación antes de activar es nueva: hoy el botón **Reentrenar** reemplaza el modelo aunque empeore. Con pocos datos, la diferencia entre dos evaluaciones puede ser ruido.

## Límites de crecimiento

| Punto | Por qué limita | Medida |
|---|---|---|
| Entrenamiento por sesión | Se repite para cada visita | Compartir el modelo con `st.cache_resource` e invalidarlo al activar una versión |
| Grafo | Calcula la similitud de todos los reportes contra todos; el costo crece de forma cuadrática | Calcular solo sobre los reportes visibles |
| Recomendación | Vectoriza todos los reportes en cada consulta | Guardar la matriz TF-IDF junto al modelo |
| Pestaña Repositorio | Carga toda la tabla | Filtrar y paginar en SQL |
| Una sola instancia | CPU y memoria compartidas por todas las sesiones | Fase 4: contenedores y API separada |

## Evolución posterior (fase 4)

Solo si las mediciones muestran que Community Cloud no alcanza o si otros sistemas necesitan el clasificador.

```mermaid
flowchart LR
    U[Personas usuarias] --> UI[Interfaz Streamlit<br/>contenedor]
    X[Otros sistemas] --> API
    UI --> API[API FastAPI<br/>modelo, una o varias réplicas]
    API --> PG[(Supabase PostgreSQL<br/>+ búsqueda de texto o pgvector)]
    API --> ST[(Supabase Storage)]
    W[Tarea de reentrenamiento] --> PG
    W --> ST
```
