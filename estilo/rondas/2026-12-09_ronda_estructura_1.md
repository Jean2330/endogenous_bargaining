# Ronda de estructura 1

**Borrador:** `bargainigpower_draft.tex`, copia de trabajo del 2026-12-09. Parte del commit `52ff16b` más los cambios sin commitear de ese día (arreglo del conjunto factible, etiquetas de ejes, displays en la prueba de la Proposición B.1). Páginas citadas: las del PDF compilado de esa copia, 21 pp.
**Alcance:** todo el documento: §1 (1.1 a 1.5), Apéndice A y Apéndice B.
**Criterio:** estructura, según `estilo/criterios.md`: resultado principal primero, intuición antes del formalismo, cada sección se entiende sola, nada usado una vez, argumentos informales con hogar formal.
**Fecha:** 2026-12-09. Una sola pasada de un solo lector (Claude, con la conversación). Falta lector en frío. No se revisó la matemática.

## 0. Cómo está armado hoy

| Parte | Páginas | Contenido |
|---|---|---|
| 1.1 Basic Setup | 1 a 2 | Tiempo, tecnología, contrato lineal, pagos, Observación 1.1 sobre renegociación |
| 1.2 Symmetric information | 2 a 3 | Primer mejor: a^FB, S^FB |
| 1.3 Moral hazard | 3 a 6 | IC, C(β) y D(β), β^eff, S^eff, pérdida de eficiencia, Figura 1 |
| 1.4 Principal as designer | 6 a 9 | Lagrangiano completo, μ = 1, vuelve a β^eff, α^PD, Π^PD |
| 1.5 Nash bargaining | 9 a 15 | LL, problema de Nash, régimen holgado, umbral W̄, régimen restringido, Proposición 1.1, FOC, λ, Figura 2, Observación 1.2 (bienestar) |
| Apéndice A | 16 a 19 | Lema A.1 (acotamiento de β*), Supuesto A.1, Figura 3 |
| Apéndice B | 18 a 21 | Proposición B.1 (dirección de λ'(W)), ley de movimiento del logit, Figura 4 |

El paper no tiene resumen, introducción ni conclusión. El resultado que lo justifica, que el poder de negociación realizado λ se aparta de δ cuando la responsabilidad limitada (LL) ata y depende de la riqueza, aparece por primera vez en las pp. 12 a 14, y su dirección solo en la p. 18.

## 1. Estructura (S)

| Id | Prioridad | Dónde | Hallazgo | Propuesta |
|---|---|---|---|---|
| S1 | Alta | Todo el documento | No hay resumen ni introducción. El lector llega a la p. 12 sin saber qué se busca. El overview de timing y reglas ya contiene la historia en lenguaje llano. | Una introducción de página y media: la pregunta, el mecanismo en tres pasos (α es transferencia pura, así que λ = δ; cuando la LL ata, β hace doble trabajo y λ se aparta de δ; la riqueza mueve el piso de la LL y con él λ) y el resultado. La literatura corta va aquí. Decisión de Jean (Q1). |
| S2 | Alta | pp. 14 y 18 | La dirección de λ(W) es el resultado central y vive en el Apéndice B (Proposición B.1, con una condición de signo y solo para ν ≥ κ). El cuerpo dice "λ_t ≠ δ" y "history-dependent" (p. 14) sin decir en qué sentido. | Subir el enunciado de la Proposición B.1 al cuerpo, justo después del régimen restringido, con su intuición (el efecto directo de la transferencia domina al indirecto de incentivos). La prueba se queda en el apéndice. La Figura 4 sube con ella. |
| S3 | Alta | pp. 2 a 9 | Tres subsecciones de benchmarks ocupan unas 7 de las 15 páginas del cuerpo antes de llegar a la LL, que es lo que produce el resultado. La de principal diseñador (pp. 6 a 9) vuelve a derivar β^eff paso a paso (S' calculada dos veces, una en 1.3 y otra en 1.4) y se usa después una sola vez: el límite δ → 0 del régimen holgado (p. 10). | Dejar 1.2 y 1.3 (de ahí salen a^FB, S^FB, β^eff, S^eff, C y D) y comprimir 1.4 a un párrafo: con μ = 1 el problema del principal es maximizar S, así que β = β^eff, α^PD = CE̅ − C(β^eff) y Π^PD = S^eff − CE̅. El Lagrangiano completo pasa a un apéndice o se quita. Decisión de Jean (Q2). |
| S4 | Media | p. 4 | La discusión de la segunda raíz de S, "which may lie above, at, or below 1", y de la condición 2β^eff < 1 no se usa después en ninguna parte. Son unas 15 líneas de álgebra más una interpretación. | Cortar, o dejar la interpretación en una frase si Jean quiere conservar la idea de que algunos β dan excedente negativo. Regla: nada que se use una vez (Thomson 2.5). |
| S5 | Media | pp. 12 a 13 | El bloque de curvatura del régimen restringido es una cadena de unos 30 renglones: derivadas, fórmula de la segunda derivada, cálculo de M, signos, y recién al final la Proposición 1.1. Los párrafos se separan con "\\" y no con párrafos reales, y la intuición ("redistributing is costly") llega después del enunciado. La Proposición 1.1 solo se cita dentro del Apéndice A (prueba del Lema A.1), como condición suficiente para la unicidad de la solución de Nash, y el cuerpo no la usa. | Enunciar primero la proposición con su intuición, mover el cálculo de M al apéndice, y decir en una frase dónde se usa la concavidad (unicidad de la solución de Nash, en el Apéndice A). Pregunta Q3. Corrección del 2026-12-09: la versión original de este hallazgo decía que la proposición no se citaba en ninguna parte; la búsqueda había cortado las líneas largas. |
| S6 | Media | pp. 9 a 15 | La subsección 1.5 tiene siete páginas y mezcla: definición de la LL, problema de Nash, régimen holgado, umbral W̄, prueba de que la LL ata, régimen restringido, concavidad, λ y observación de bienestar. W̄ se define dentro del "Case 1" (p. 11), antes de que el lector sepa por qué importa. Los títulos "Case 1" y "Case 2" no dicen nada. | Partir en subsecciones con nombre propio: Régimen holgado, Umbral de riqueza, Régimen restringido, Poder de negociación realizado, Bienestar. Usar los mismos nombres que en el resto del proyecto (slack y binding). La prueba de que la LL ata (p. 11) pasa a un lema corto. |
| S7 | Media | pp. 9 a 10 | El párrafo que define la LL tiene unas 25 líneas y seis ideas: el piso, γ_w, evaluar en y̲, soporte no acotado, y̲ como constante exógena y su signo. | Un párrafo para el piso y γ_w, y otro para y̲. El argumento de por qué y̲ es constante exógena puede ir en una nota al pie o en una observación. |
| S8 | Media | pp. 1 y 9 | El setup habla de "the public state" en t = 0 sin haber definido W_t, y la LL, que es una restricción del modelo, se introduce 8 páginas después, dentro de la solución. Además "at t = 0" choca con el índice de periodo. | Poner en 1.1 todo lo que es primitivo: la riqueza W_t como estado, el piso w̲(W_t), δ y los pagos de desacuerdo. La subsección de Nash arranca entonces directo en el problema. Cambiar "at t = 0" por etapas (por ejemplo etapas I a V). |
| S9 | Media | pp. 14 a 15 | La Observación 1.2 contiene un resultado propio: la descomposición de la pérdida de eficiencia en riesgo moral más distorsión de negociación, con tres propiedades de Δ(W), y depende de la Proposición B.1 del apéndice. Está en entorno de observación. | Pregunta Q4: promoverla a proposición, con la descomposición como enunciado y las tres propiedades como corolario o párrafo de intuición. |
| S10 | Media | pp. 19 a 21 | El Apéndice B termina con una ley de movimiento del logit de λ (ℓ_t, nunca definida) y con la Figura 4, que dependen del entorno dinámico que el paper no tiene. El Apéndice A también promete, en su último párrafo, un argumento de continuidad y compacidad "once the dynamic environment ... [is] added". | Quitar ambos hasta que entre la sección dinámica, o escribir una frase que defina ℓ_t y diga que se desarrolla más adelante. La promesa del Apéndice A se mueve a las notas internas. La Figura 4 sí tiene sentido en el cuerpo si se limita a mostrar λ contra W sin los choques. |
| S11 | Baja | Figuras 2 a 4 | La información va en rojo y azul, y los pies no dicen cuál curva es cuál en blanco y negro. Los pies de "Source: Own elaboration" vienen del formato de tesis. | Distinguir con línea continua y discontinua y con etiquetas. Quitar "Source: Own elaboration". |
| S12 | Baja | pp. 16 y 18 | Los títulos de los apéndices llevan el prefijo "Appendix:" bajo la etiqueta "A" y "B". | "A. Boundedness of the equilibrium slope" y "B. Direction of λ'(W)". |

## 2. Lo que ya funciona

- La Observación 1.1 sobre renegociación está en el sitio correcto: justifica el timing justo cuando aparece.
- El párrafo de apertura de 1.5 dice para qué sirve la subsección y qué cambia frente a los benchmarks.
- La frase de la p. 13 que explica por qué β hace doble trabajo cuando la LL ata ("β_t is being asked to perform two tasks simultaneously") es la intuición central del paper. Dice lo correcto y merece estar en la introducción.
- Las pruebas de los apéndices ya están separadas del cuerpo.

## 3. Esqueleto propuesto

0. Resumen e introducción (S1).
1. **Modelo.** 1.1 Setup completo: timing, tecnología, contrato, pagos, estado W_t, piso de la LL, δ y desacuerdos (S8). Observación sobre renegociación.
2. **Contrato eficiente.** 2.1 Primer mejor (corto). 2.2 Riesgo moral: β^eff, S^eff, Figura 1. Observación sobre el principal diseñador, un párrafo (S3, S4).
3. **Negociación de Nash con LL.** 3.1 Régimen holgado: frontera lineal, λ = δ. 3.2 Umbral W̄. 3.3 Régimen restringido: β con doble función, frontera curva (S5). 3.4 Resultado: λ(W) decrece hasta δ en W̄ (S2), con ejemplo numérico y figura. 3.5 Bienestar (S9).
4. (Pendiente) Dinámica (S10).

Apéndices: A. Concavidad de la frontera (cálculo de M). B. Acotamiento de β*. C. Dirección de λ'(W).

## 4. Preguntas para Jean

| Q | Qué dice el texto ahora | Qué diría | Por qué |
|---|---|---|---|
| Q1 | No hay introducción | Introducción corta con el mecanismo y el resultado | El lector no sabe qué busca hasta la p. 12 |
| Q2 | 1.4 ocupa 3 páginas | Un párrafo, y el Lagrangiano al apéndice | Repite β^eff y se usa una vez |
| Q3 | La Proposición 1.1 se enuncia al final de un cálculo y el cuerpo no la usa | Enunciado primero con su uso, cálculo al apéndice | Hoy el lector no sabe para qué sirve |
| Q4 | La descomposición de bienestar es una observación | Proposición | Es un resultado propio y depende de otro del apéndice |
| Q5 | El logit y la Figura 4 anticipan la dinámica | Quitarlos hasta la sección dinámica, o definirlos | ℓ_t no está definido y el entorno dinámico no existe en el paper |

## 5. Pendiente para otras rondas

- **Notación (N).** β_t^* sugiere variación en el tiempo donde la parte estática no la tiene (β^eff sin subíndice ya cubre el nivel constante). μ se usa como multiplicador en 1.4 y fue durante un tiempo el nombre de θ²/k. ℓ_t no está definida. Δ(W) y Δ_t no coexisten, pero conviene comprobarlo.
- **Frases (F) y repeticiones (R).** Quedan sin tocar: las frases tipo "Note that ..." y "Put differently ...", los recordatorios ("recall from Section 1.3"), la repetición de que α es una transferencia pura (pp. 2, 7, 10, 14) y los "this is worth examining".
- **Segunda lectura.** Un lector en frío (subagente sin la conversación) sobre la versión que salga de aplicar S1 a S10.
- **Primera versión de trabajo.** Si Jean aprueba el esqueleto, la versión 1 va en `borradores/2026-12-09_bargaining_v1.tex` con una caja de decisión por cada Q.
