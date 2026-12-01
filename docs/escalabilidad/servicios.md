# Servicios

## Servicios a usar

| Servicio | Función en el proyecto | Necesario desde |
|---|---|---|
| **GitHub** | Repositorio del código y origen del despliegue | Ya en uso |
| **Streamlit Community Cloud** | Ejecuta la interfaz y el modelo en el mismo proceso | Fase 1 |
| **Supabase PostgreSQL** | Almacena reportes, correcciones y el registro de modelos | Fase 1 |
| **GitHub Actions** | Ejecuta las pruebas en cada push | Fase 2 |
| **Supabase Storage** | Guarda los archivos de cada versión del modelo | Fase 3 (opcional) |

### Streamlit Community Cloud

- Admite Streamlit directamente. El despliegue está descrito en el [README principal](../../README.md).
- Recursos documentados: de 0.078 a 2 núcleos de CPU, de 690 MB a 2.7 GB de memoria y hasta 50 GB de almacenamiento. El disco no debe usarse como almacenamiento permanente.
- Una app sin tráfico durante 12 horas entra en reposo; cualquier persona con acceso puede despertarla.
- Las credenciales se configuran en los *secrets* de la app, no en el repositorio.

Fuentes: [gestión de la app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app), [secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).

### Supabase PostgreSQL

- PostgreSQL administrado: persistencia, restricciones, transacciones y escrituras concurrentes.
- Plan gratuito: 500 MB de base de datos por proyecto. Un proyecto con muy poca actividad durante una semana se pausa (conserva sus datos). Conviene comprobar que esté activo antes de una demostración.
- Conexión desde la app: **session pooler** (puerto 5432), que funciona en redes IPv4. La conexión directa usa IPv6 por defecto. La cadena exacta se copia del panel **Connect** del proyecto.

Fuentes: [conexión a la base](https://supabase.com/docs/guides/database/connecting-to-postgres), [facturación](https://supabase.com/docs/guides/platform/billing-on-supabase), [pausa por inactividad](https://supabase.com/kb/faqs/platform/free-project-pausing).

### Supabase Storage

- Servicio de archivos organizado en *buckets*. Se usaría un bucket privado llamado `modelos`.
- El plan gratuito incluye 1 GB de archivos.
- Es opcional: con el tamaño actual (100 reportes) reentrenar desde la base es suficiente. Solo aporta si se quiere comparar versiones o volver a una anterior.

Fuente: [control de acceso](https://supabase.com/docs/guides/storage/security/access-control).

### GitHub Actions

- Ejecutaría `python -m pytest -q` con las dependencias de `requirements-dev.txt`.
- Las pruebas deben correr contra SQLite o una base de pruebas, **nunca** contra producción (ver [riesgos](plan-migracion.md#riesgos)).

## Credenciales

| Variable | Uso | Fase |
|---|---|---|
| `SUPABASE_DB_URL` | Conexión a PostgreSQL | 1 |
| `SUPABASE_URL` | API de Supabase (Storage) | 3 |
| `SUPABASE_SECRET_KEY` | Clave secreta (`sb_secret_...`) para Storage, solo en el servidor | 3 |

```toml
# .streamlit/secrets.toml (solo local; agregarlo a .gitignore antes de crearlo)
SUPABASE_DB_URL = "postgresql+psycopg://postgres.<ref>:<contraseña>@<host-del-pooler>:5432/postgres?sslmode=require"
SUPABASE_URL = "https://<ref>.supabase.co"
SUPABASE_SECRET_KEY = "sb_secret_..."
```

Supabase anunció que retirará las claves `anon` y `service_role` a inicios de 2027, por eso se usa la clave secreta nueva ([claves de API](https://supabase.com/docs/guides/api/api-keys)).

## Dependencias nuevas

| Paquete | Para qué | Fase |
|---|---|---|
| `sqlalchemy` | Acceso a la base y pool de conexiones | 1 |
| `psycopg[binary]` | Controlador de PostgreSQL | 1 |
| `supabase` | Cliente de Storage | 3 |

## Alternativas descartadas o aplazadas

| Alternativa | Decisión | Motivo |
|---|---|---|
| **Vercel** | Descartada | Streamlit mantiene una conexión WebSocket y estado en memoria por usuario. En Vercel los WebSockets están en beta, la conexión se corta al alcanzar la duración máxima (300 s en Hobby) y una reconexión puede llegar a otra instancia ([detalle](https://vercel.com/kb/guide/do-vercel-serverless-functions-support-websocket-connections)). |
| **SQLite en la nube de Streamlit** | Reemplazada | Los datos se pierden al reiniciarse la app. Se conserva para desarrollo y pruebas. |
| **MLflow** | Descartada por ahora | Excesivo para un solo modelo pequeño. |
| **Servicio de contenedores (Render, Railway)** | Aplazada a la fase 4 | Útil si Community Cloud se queda corto de recursos. |
| **API separada con FastAPI** | Aplazada a la fase 4 | Solo se justifica si otros sistemas deben consumir el clasificador. |
