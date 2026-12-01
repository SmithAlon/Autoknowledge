# Escalabilidad de AutoKnowledge

Propuesta para pasar del prototipo actual (Streamlit + SQLite) a un sistema con almacenamiento persistente y capaz de crecer.

> **Estado:** es un diseño. Nada de lo marcado como «propuesto» está implementado; el código de la aplicación no cambia con estos documentos.
> Los datos sobre planes y límites de servicios externos se consultaron el 30 de noviembre de 2026 y pueden cambiar.

## Contenido

| Documento | Qué responde |
|---|---|
| [servicios.md](servicios.md) | Qué servicios usar, para qué, con qué límites y cuáles se descartaron |
| [arquitectura.md](arquitectura.md) | Esquemas de la arquitectura actual y la propuesta, y sus flujos |
| [datos.md](datos.md) | Modelo de datos en PostgreSQL, almacenamiento de modelos y seguridad |
| [plan-migracion.md](plan-migracion.md) | Fases, cambios por archivo, criterios de aceptación y riesgos |

## Decisión resumida

| Necesidad | Hoy | Propuesta |
|---|---|---|
| Interfaz y ejecución | Streamlit en local o Community Cloud | Streamlit Community Cloud |
| Reportes y correcciones | SQLite (archivo local) | Supabase PostgreSQL |
| Modelo entrenado | Memoria de cada sesión | Compartido en la app y reconstruido desde los datos validados |
| Versiones del modelo (opcional) | No existen | Supabase Storage + tabla `modelos` |
| Código y pruebas | GitHub, pruebas manuales | GitHub + GitHub Actions |

## Problemas que resuelve

1. En Community Cloud la base SQLite se reinicia junto con la app.
2. El modelo reentrenado se pierde al refrescar la página y es distinto en cada sesión.
3. El ID de un reporte se calcula contando filas, así que dos registros simultáneos pueden chocar.
4. Las recomendaciones y el grafo solo usan el CSV original, no los reportes nuevos.
