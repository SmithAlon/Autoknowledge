# Plan de migración

Cada fase se desarrolla en una rama, se prueba y se integra a `main` por separado.

## Fase 1: datos persistentes

| Archivo | Cambio |
|---|---|
| `src/db.py` | Usar SQLAlchemy: PostgreSQL si existe `SUPABASE_DB_URL`, SQLite si no |
| `src/db.py` | Adaptar parámetros, esquema y carga inicial; ID generado por la base |
| `src/db.py` | `validar` guarda la corrección y actualiza el reporte en una transacción |
| `app.py` | Cachear un pool de conexiones en lugar de una sola conexión |
| `requirements.txt` | Añadir `sqlalchemy` y `psycopg[binary]` |
| `.gitignore` | Excluir `.streamlit/secrets.toml` |

Pasos en Supabase: crear el proyecto, ejecutar el [esquema](datos.md#esquema-propuesto-para-postgresql), copiar la cadena del session pooler y guardarla en los *secrets*.

**Datos locales:** los reportes nuevos que existan en `data/autoknowledge.db` no se migran solos. Si se quieren conservar, exportarlos antes e importarlos, y después ajustar la secuencia `reportes_num` al mayor ID.

**Listo cuando:** un reporte creado sigue disponible tras reiniciar la app, dos registros simultáneos reciben IDs distintos y la app funciona sin credenciales usando SQLite.

## Fase 2: modelo consistente y pruebas automáticas

| Archivo | Cambio |
|---|---|
| `app.py` | Entrenar con `db.datos_entrenamiento(con)` y compartir el modelo con `st.cache_resource` |
| `app.py` | Similares y grafo sobre el repositorio, no solo sobre el CSV |
| `app.py` | Activar el modelo reentrenado solo si no empeora |
| `tests/` | Usar una base temporal aislada |
| `.github/workflows/` | Ejecutar las pruebas en cada push |

**Listo cuando:** tras validar y reentrenar, otra sesión usa el mismo modelo; refrescar no lo revierte; las pruebas pasan en GitHub Actions.

## Fase 3: versiones del modelo (opcional)

Crear el bucket privado `modelos`, guardar cada versión y registrar sus métricas.

**Listo cuando:** se puede volver a una versión anterior sin cambiar el código.

## Fase 4: separar servicios (solo si hace falta)

Señales para iniciarla: la app alcanza los límites de memoria o CPU, las respuestas se vuelven lentas con varias personas, u otro sistema necesita clasificar reportes. Ver el [esquema](arquitectura.md#evolución-posterior-fase-4).

## Riesgos

| Riesgo | Mitigación |
|---|---|
| **Las pruebas actuales borran `data/autoknowledge.db`** | Respaldar los datos locales antes de ejecutarlas; aislar la ruta y no definir `SUPABASE_DB_URL` en las pruebas |
| El proyecto gratuito de Supabase se pausa | Revisarlo antes de cada demostración o usar un plan de pago |
| Reentrenar con reportes mal validados empeora el modelo | Comparar métricas antes de activar y conservar la bitácora de correcciones |
| Los reportes archivados automáticamente nunca se revisan | Revisar periódicamente una muestra |
| Más sesiones implican más conexiones | Usar un pool pequeño y reutilizarlo |
