# AutoKnowledge

Sistema inteligente de clasificación y recuperación de reportes operativos (Proyecto Final, Parte 2 · Equipo 04).
Clasifica reportes con **TF-IDF + Regresión Logística**, archiva solo los de alta confianza, manda el resto a revisión
humana, aprende de las correcciones, recomienda reportes similares (similitud coseno) y muestra un grafo de conocimiento navegable.

## Ejecutar

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Se abre en http://localhost:8501. La base SQLite (`data/autoknowledge.db`) se crea sola en la primera ejecución a partir de
`data/reportes_etiquetados.csv`. Para empezar de cero, borra ese archivo.

## Qué hace cada pestaña

| Pestaña | Función |
|---|---|
| Clasificar | Ingresa un reporte → categoría sugerida, confianza, ruta (A archivo automático / B revisión humana), términos clave y 3 reportes similares con su similitud. Permite confirmar o corregir. |
| Pendientes | Bandeja del Track B: confirmar o corregir la categoría. La decisión humana prevalece sobre el modelo. |
| Repositorio | Búsqueda por contenido (similitud coseno) y filtros por categoría y estado. |
| Grafo | Reporte · Categoría · Término clave, con relaciones *pertenece a*, *contiene* y *es similar a*. Vistas: por categoría, vecindad de un reporte, último reporte clasificado. |
| Métricas | Precision, Recall, F1, matriz de confusión, análisis de umbral, bitácora de correcciones y botón de reentrenamiento. |

## Estructura

```
app.py                       interfaz Streamlit
src/nlp.py                   limpieza, stopwords y derivación ligera (primeras 6 letras)
src/model.py                 entrenamiento, validación cruzada, predicción, recomendación
src/db.py                    repositorio SQLite (reportes y correcciones)
src/grafo.py                 grafo de conocimiento con pyvis
data/reportes_etiquetados.csv  dataset (100 reportes, 3 categorías)
tests/                       casos de prueba (Parte 4) y pruebas automáticas
docs/                        arquitectura, métricas y resultados de pruebas
generar_metricas.py          regenera docs/metricas.md
```

## Pruebas

```bash
pip install -r requirements-dev.txt
python -m pytest -q                    # 6 pruebas
python -m tests.casos_prueba           # regenera docs/resultados_pruebas.md (5 casos)
python generar_metricas.py             # regenera docs/metricas.md
```

## Despliegue en Streamlit Community Cloud

1. Sube esta carpeta a un repositorio de GitHub (público o privado).
2. En https://share.streamlit.io → *New app* → elige el repositorio, rama `main` y archivo principal `app.py`.
3. Deploy. Copia el enlace público para la entrega.

El sistema de archivos de Streamlit Cloud es efímero: la base SQLite se reinicia cuando la app se reinicia, y el repositorio vuelve
al dataset original. Es suficiente para la demostración.

## Limitaciones conocidas

- El dataset tiene 100 reportes y 3 categorías; la exactitud medida es ~79 % (ver `docs/metricas.md`).
- El modelo no tiene una clase «ninguna»: un texto fuera del dominio recibe la categoría más cercana con baja confianza, y solo el umbral lo manda a revisión.
- El dataset no incluye pedidos, unidades ni incidencias, por lo que el grafo se limita a Reporte, Categoría y Término clave.
- Sin control de acceso por roles ni OCR de documentos escaneados.
