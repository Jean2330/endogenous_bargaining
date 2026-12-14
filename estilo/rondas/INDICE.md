# Índice de rondas de auditoría

Una fila por ronda. Cada ronda dice a qué versión del borrador se refiere (archivo y fecha).

| Ronda | Fecha | Versión del borrador | Alcance | Archivo |
|---|---|---|---|---|
| Estructura 1 | 2026-12-09 | `bargainigpower_draft.tex`, copia de trabajo del 2026-12-09 (commit `52ff16b` más cambios sin commitear) | Documento completo, 21 pp. | `estilo/rondas/2026-12-09_ronda_estructura_1.md` (12 hallazgos S: 3 altos, 7 medios, 2 bajos; 5 preguntas para Jean; una pasada, sin lector en frío) |
| Lectura en frío 1 | 2026-12-09 | `borradores/2026-12-09_bargaining_v4_limpio.pdf` (v4, 19 pp.) | Documento completo; lector sin la conversación, una pasada, con prueba de comprensión de la sección 1 | `estilo/rondas/2026-12-09_lectura_en_frio_1_v4.md` (41 hallazgos L: 19 altos, 16 medios, 6 bajos; 5 preguntas para Jean) |
| Lectura en frío 2 | 2026-12-09 | `borradores/2026-12-09_bargaining_v7_limpio.pdf` (v7, 21 pp.) | Documento completo, con prueba de comprensión de las secciones 1 y 4; lector distinto del de la lectura 1 | `estilo/rondas/2026-12-09_lectura_en_frio_2_v7.md` (49 hallazgos M: 12 altos, 27 medios, 10 bajos; preguntas Q6 a Q10 nuevas) |
| Lectura en frío 3 | 2026-12-14 | `borradores/2026-12-14_bargaining_v9_limpio.pdf` (v9, 23 pp.) | Documento completo, con prueba de comprensión de la página 1 y contraste frase por frase con el cuerpo | `estilo/rondas/2026-12-14_lectura_en_frio_3_v9.md` (14 puntos; los fuertes: Proposición 3.2 circular y cierta sin la condición (2), apéndice C falso al final) |

## Versiones de trabajo

| Versión | Fecha | Parte de | Qué aplica | Archivos |
|---|---|---|---|---|
| v1 | 2026-12-09 | `bargainigpower_draft.tex` (copia de trabajo del 2026-12-09) | Ronda de estructura 1: S1 a S12 con las propuestas por defecto; una caja de decisión por pregunta Q1 a Q5 y por los cambios S4, S6, S8, S2, S10 a S12. Sin lector en frío, sin revisión de Jean. | `borradores/2026-12-09_bargaining_v1.tex`, `..._marcado.pdf` (23 pp.), `..._limpio.pdf` (20 pp.) |
| v2 | 2026-12-09 | v1 | Sin resumen ni introducción. Modelo reescrito de los actores a las reglas (jugadores y tecnología, riqueza y negociación, timing en cinco etapas numeradas) sin promesas a futuro. Quedan sin tocar las secciones 2 a 4 (benchmarks, Nash), que aún tienen referencias hacia adelante. Sin lector en frío. | `borradores/2026-12-09_bargaining_v2.tex`, `..._marcado.pdf` (23 pp.), `..._limpio.pdf` (19 pp.) |
| v3 | 2026-12-09 | v2 | Modelo en dos subsecciones (Preliminaries; Timing and bargaining) y etapa 5 sin fórmula. | `borradores/2026-12-09_bargaining_v3.tex`, `..._marcado.pdf`, `..._limpio.pdf` (19 pp.) |
| v4 | 2026-12-09 | v3 | Modelo sin subsecciones, como Holmström-Milgrom, Spear-Srivastava, Thomas-Worrall y Battaglini. | `borradores/2026-12-09_bargaining_v4.tex`, `..._marcado.pdf`, `..._limpio.pdf` |
| v5 | 2026-12-09 | v4 | Sección 4 nueva, Dynamic environment (tesis 3.5): ley de movimiento de la riqueza, suficiencia de la riqueza como estado, valores de continuación y Definición 4.1 de Nash recursivo. Secciones 1 a 3 sin tocar; hallazgos de la lectura en frío 1 siguen sin aplicar. Sin lector en frío. | `borradores/2026-12-09_bargaining_v5.tex`, `..._marcado.pdf` (25 pp.), `..._limpio.pdf` (20 pp.) |
| v6 | 2026-12-09 | v5 | Equilibrio estacionario de Markov (tesis 3.6) en la sección 4: dominio, supuesto 4.1, Definición 4.2 y mapa T. Sin la Proposición de existencia (la prueba de la tesis tiene cuatro problemas, en la caja y en NOTES.md). Sin lector en frío. | `borradores/2026-12-09_bargaining_v6.tex`, `..._marcado.pdf` (27 pp.), `..._limpio.pdf` (21 pp.) |
| v7 | 2026-12-09 | v6 | Existencia del PMSE como Supuesto 4.2, por decisión de Jean, mientras no haya prueba. | `borradores/2026-12-09_bargaining_v7.tex`, `..._marcado.pdf`, `..._limpio.pdf` |
| v8 | 2026-12-14 | v7 | Q6 respondida: el costo del esfuerzo entra en la riqueza pública, como la tesis. Párrafo de la ley reescrito, Lema 4.1 nuevo (a* sigue óptimo si V_A(W)+W/ρ es no decreciente; condición sin verificar) y tres frases corregidas (M41, M44, M47). Sin lector en frío. | `borradores/2026-12-14_bargaining_v8.tex`, `..._marcado.pdf` (29 pp.), `..._limpio.pdf` (22 pp.) |
| v9 | 2026-12-14 | v8 | El modelo abre con la pregunta, un periodo en palabras, un diagrama del ciclo de la riqueza (Figura 1) y el resultado principal. Responde a L21 y M21. Revisada en la lectura en frío 3. | `borradores/2026-12-14_bargaining_v9.tex`, `..._marcado.pdf` (30 pp.), `..._limpio.pdf` (23 pp.) |
| Esqueleto 1 | 2026-12-14 | v9 | Orden nuevo pedido por Jean (referencia: Rubinstein): pregunta, identidad de Nash sobre una frontera, origen de la frontera, un teorema, dinámica. Solo enunciados, transiciones y pruebas cortas. Teorema sin la condición (2) ni nu>=kappa; pendiente de auditoría. | `borradores/2026-12-14_esqueleto_v1.tex`, `..._marcado.pdf` (5 pp.), `..._limpio.pdf` (3 pp.) |
