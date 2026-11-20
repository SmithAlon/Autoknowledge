# Resultados de las pruebas (umbral de confianza = 70%)

| # | Entrada | Resultado esperado | Resultado obtenido | ¿Cumple? |
|---|---|---|---|---|
| 1. Consulta válida | El servidor de correo no envía mensajes y varios usuarios no pueden iniciar sesión en la red. | Categoría Soporte Técnico | Soporte Técnico · confianza 98% · ruta A (archivo automático) · más similar: REP-005 (Soporte Técnico, 0.40) | Sí |
| 2. Consulta similar a un reporte existente | Un colaborador necesita una constancia que indique su puesto y su antigüedad en la empresa. | Categoría Recursos Humanos y reporte más similar de Recursos Humanos | Recursos Humanos · confianza 85% · ruta A (archivo automático) · más similar: REP-033 (Recursos Humanos, 0.87) | Sí |
| 3. Consulta ambigua | Se solicita revisar el costo y la instalación de las licencias para el personal nuevo. | Confianza menor al umbral (Track B, revisión humana) | Recursos Humanos · confianza 62% · ruta B (revisión humana) · más similar: REP-032 (Recursos Humanos, 0.23) | Sí |
| 4. Información inexistente (fuera del dominio) | El equipo de fútbol ganó el campeonato anoche y los aficionados festejaron en la plaza. | Confianza menor al umbral (Track B); no debe archivarse sola | Soporte Técnico · confianza 55% · ruta B (revisión humana) · más similar: REP-052 (Soporte Técnico, 0.36) | Sí |
| 5. Caso de mayor complejidad (dos temas en un reporte) | Se detectó una factura duplicada del proveedor de internet y además la red inalámbrica del almacén pierde señal. | Confianza menor al umbral (Track B) porque mezcla Finanzas y Soporte Técnico | Soporte Técnico · confianza 65% · ruta B (revisión humana) · más similar: REP-042 (Soporte Técnico, 0.55) | Sí |

**Casos que cumplen: 5 de 5.**

Entradas inválidas: la interfaz rechaza un texto de menos de 3 palabras con el mensaje «El reporte es demasiado corto» (probado con AppTest, ver tests/test_app.py).