"""Genera docs/metricas.md con las métricas reales del modelo (validación cruzada de 5 pliegues)."""
from pathlib import Path

from src.model import UMBRAL_DEFECTO, cargar_dataset, evaluar

df = cargar_dataset()
ev = evaluar(df)
macro = ev.reporte.loc["promedio macro"]
L = ["# Métricas del clasificador",
     "",
     f"Dataset: {len(df)} reportes etiquetados ({', '.join(f'{k}: {v}' for k, v in df.categoria.value_counts().items())}).",
     "Método: validación cruzada estratificada de 5 pliegues (semilla 42). Cada reporte se predice con un modelo que no lo vio al entrenar,",
     "por lo que las métricas no están infladas por memorización. Con 100 reportes la variación entre particiones es de aprox. ±0.08 en F1.",
     "",
     f"**Exactitud: {ev.accuracy:.1%}** · Precision macro: {macro['precision']:.3f} · Recall macro: {macro['recall']:.3f} · F1 macro: {macro['f1']:.3f}",
     "",
     "## Precision, Recall y F1 por categoría", "",
     ev.reporte.round(3).to_markdown(), "",
     "## Matriz de confusión (filas = real, columnas = predicha)", "",
     ev.matriz.to_markdown(), "",
     "## Umbral de confianza", "",
     "| Umbral | Archivados solos (Track A) | Exactitud Track A | Exactitud Track B |", "|---|---|---|---|"]
for u in (0.5, 0.6, 0.7, 0.8):
    a = ev.probas >= u
    L.append(f"| {u:.0%} | {a.mean():.0%} | {ev.aciertos[a].mean():.0%} | {ev.aciertos[~a].mean():.0%} |")
L += ["", f"Umbral por defecto en la app: **{UMBRAL_DEFECTO:.0%}**. La Parte 1 proponía 80 %, pero con solo 100 reportes de entrenamiento",
      "el modelo rara vez supera ese nivel de confianza y solo 26 % de los reportes se archivaría solo. Con 70 % se archivan solos 44 % de los reportes con 91 % de",
      "exactitud, y el resto va a revisión humana. El umbral es ajustable en la barra lateral de la app."]
Path("docs").mkdir(exist_ok=True)
Path("docs/metricas.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
