"""Casos de prueba de AutoKnowledge (Parte 4 del proyecto).

Los resultados esperados se definieron ANTES de ejecutar el sistema. El script ejecuta cada caso contra
el modelo entrenado con el dataset completo y escribe docs/resultados_pruebas.md con lo que realmente
se obtuvo. Uso:  python -m tests.casos_prueba
"""
from __future__ import annotations

from pathlib import Path

from src.model import UMBRAL_DEFECTO, cargar_dataset, entrenar, predecir, similares
from src.nlp import limpiar

RAIZ = Path(__file__).resolve().parent.parent

# (nombre, entrada, descripción del resultado esperado, función que decide si cumple)
CASOS = [
    ("1. Consulta válida",
     "El servidor de correo no envía mensajes y varios usuarios no pueden iniciar sesión en la red.",
     "Categoría Soporte Técnico",
     lambda r, s: r["categoria"] == "Soporte Técnico"),
    ("2. Consulta similar a un reporte existente",
     "Un colaborador necesita una constancia que indique su puesto y su antigüedad en la empresa.",
     "Categoría Recursos Humanos y reporte más similar de Recursos Humanos",
     lambda r, s: r["categoria"] == "Recursos Humanos" and s.iloc[0]["categoria"] == "Recursos Humanos"),
    ("3. Consulta ambigua",
     "Se solicita revisar el costo y la instalación de las licencias para el personal nuevo.",
     "Confianza menor al umbral (Track B, revisión humana)",
     lambda r, s: not r["automatico"]),
    ("4. Información inexistente (fuera del dominio)",
     "El equipo de fútbol ganó el campeonato anoche y los aficionados festejaron en la plaza.",
     "Confianza menor al umbral (Track B); no debe archivarse sola",
     lambda r, s: not r["automatico"]),
    ("5. Caso de mayor complejidad (dos temas en un reporte)",
     "Se detectó una factura duplicada del proveedor de internet y además la red inalámbrica del almacén pierde señal.",
     "Confianza menor al umbral (Track B) porque mezcla Finanzas y Soporte Técnico",
     lambda r, s: not r["automatico"]),
]

# Casos de entrada inválida (validados por la interfaz, no por el modelo)
ENTRADAS_INVALIDAS = [("texto vacío", ""), ("una sola palabra", "servidor")]


def ejecutar(umbral: float = UMBRAL_DEFECTO) -> list[dict]:
    df = cargar_dataset()
    pipe = entrenar(df)
    filas = []
    for nombre, texto, esperado, cumple in CASOS:
        r = predecir(pipe, texto, umbral)
        s = similares(pipe, df, texto, 3)
        filas.append({
            "caso": nombre, "entrada": texto, "esperado": esperado,
            "categoria": r["categoria"], "confianza": r["confianza"], "ruta": r["ruta"],
            "similar_1": f"{s.iloc[0]['id']} ({s.iloc[0]['categoria']}, {s.iloc[0]['similitud']:.2f})",
            "cumple": bool(cumple(r, s)),
        })
    return filas


def a_markdown(filas: list[dict], umbral: float) -> str:
    out = [f"# Resultados de las pruebas (umbral de confianza = {umbral:.0%})", "",
           "| # | Entrada | Resultado esperado | Resultado obtenido | ¿Cumple? |", "|---|---|---|---|---|"]
    for f in filas:
        obtenido = (f"{f['categoria']} · confianza {f['confianza']:.0%} · ruta {f['ruta']} · "
                    f"más similar: {f['similar_1']}")
        out.append(f"| {f['caso']} | {f['entrada']} | {f['esperado']} | {obtenido} | {'Sí' if f['cumple'] else 'No'} |")
    ok = sum(f["cumple"] for f in filas)
    out += ["", f"**Casos que cumplen: {ok} de {len(filas)}.**", "",
            "Entradas inválidas: la interfaz rechaza un texto de menos de 3 palabras con el mensaje "
            "«El reporte es demasiado corto» (probado con AppTest, ver tests/test_app.py)."]
    return "\n".join(out)


if __name__ == "__main__":
    filas = ejecutar()
    md = a_markdown(filas, UMBRAL_DEFECTO)
    (RAIZ / "docs").mkdir(exist_ok=True)
    (RAIZ / "docs" / "resultados_pruebas.md").write_text(md, encoding="utf-8")
    print(md)
