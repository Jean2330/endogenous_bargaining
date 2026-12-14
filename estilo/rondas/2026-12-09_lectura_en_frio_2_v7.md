# Lectura en frío 2, versión 7

- Fecha: 2026-12-09.
- Versión: `borradores/2026-12-09_bargaining_v7_limpio.pdf` (21 pp.). Las páginas son las de ese PDF.
- Lector: un subagente sin la conversación y distinto del de la lectura 1. Recibió el PDF limpio y `estilo/criterios.md`. Una pasada. Dos pruebas de comprensión: una al terminar la sección 1 y otra al terminar la sección 4. Nota del lector: leyó las páginas 1 a 6 en un bloque, así que escribió la prueba (1) de memoria.
- "Juicio" es mío, cotejado contra el borrador. Nada de esto está aplicado.
- "mat" marca afirmaciones del cuerpo que el lector ve falsas, circulares o no respaldadas.
- Los ids son M1 a M49. "Coincide con Lx" remite a la lectura en frío 1 (`2026-12-09_lectura_en_frio_1_v4.md`).

## Lo principal

- **El rumbo del paper sigue apareciendo en la página 7.** Las páginas 1 a 6 son para este lector un modelo estándar de Holmström-Milgrom. Es el mismo hallazgo central de la lectura 1 (L21), y ahora sin ejemplo numérico en el cuerpo (M21, M49).
- **La sección 4 se sigue, pero termina sin ningún resultado.** El lector entendió el estado, la ley de movimiento, el problema recursivo y el equilibrio como punto fijo. Sale sin saber qué pasa con la riqueza ni con λ en el tiempo, y ve en "We take this existence as given in what follows" una promesa (M44).
- **Las opciones de salida cambian de significado entre las secciones 3 y 4 y esto sí confundió** (M9, M39). Es lo que la lectura 1 ya señalaba (L3) y que se anotó como decisión pendiente.
- **Tres afirmaciones matemáticas nuevas del cuerpo de la sección 4:** la ley de la riqueza parece revelar el esfuerzo al principal (M36); α deja de ser una transferencia pura en la dinámica, y la sección no dice qué se hereda de la sección 3 (M40); y la justificación "lineales en (α, β)" del Supuesto 4.1(i) es falsa porque la IR contiene D(β), cuadrática (M41, comprobado en el borrador).
- **El resultado central es contraintuitivo y no se interpreta.** λ cae con la riqueza, el pobre recibe más que δ, y nada dice por qué ni si "bargaining power" es la etiqueta correcta (M30).
- **Siguen las promesas, previews y repeticiones de las secciones 2 y 3**, ya anotadas (M13, M14, M16, M18, M19, M23, M24, M28).
- **El lector confirma que el timing de la sección 1 se entiende.** Reconstruyó las cinco etapas y que solo la riqueza enlaza los periodos. Sus dudas se concentran en el esfuerzo que entra en el producto de Nash (M1) y en la ley de la riqueza que llega en la página 14 (M2).

## Pruebas de comprensión

**(1) Sección 1.** Reconstrucción correcta de las cinco etapas y del enlace por la riqueza. Rumbo esperado: la riqueza entra en el piso, el reparto efectivo se separa de δ cuando el piso liga, y luego una dinámica de acumulación. Dudas: cómo se actualiza la riqueza, qué esfuerzo entra en el producto de Nash, qué es el peor nivel de producción con soporte no acotado, si las opciones de salida son de un periodo o de por vida, para qué sirve ρ, por qué contratos lineales.

**(2) Sección 4.** Entendió el estado (la riqueza), su ley de movimiento con la descomposición en deriva y choque, el problema recursivo y el equilibrio como punto fijo. No entendió: si las barras Π̄ y CE̅ siguen siendo los mismos números; por qué Γ(W) tiene restricciones de participación de un periodo; qué queda de α como transferencia pura; cómo puede ser cuasicóncavo el producto "para cualquier par de funciones continuas"; por qué W' queda en S con choque normal; para qué sirve la sección sin resultado. La sección 4 se sigue sola en lo formal y no en su razón de ser. El cambio de las opciones de salida lo confundió.

**Balance del rumbo.** Acertó que la riqueza modifica la restricción y que el reparto efectivo depende del estado. Se equivocó en el signo de λ (esperaba más poder con más riqueza) y en el peso de la dinámica (esperaba trayectorias).

**Veredicto del lector.** Seguiría después de la página 3 por oficio y después de la sección 4 solo por curiosidad sobre el signo de λ. Para retenerlo hay que mover el punto del paper a la apertura, interpretar el signo y cerrar la sección 4 con algo legible.

## Hallazgos

49 hallazgos: 12 altos, 27 medios, 10 bajos. Propuestas abreviadas.

| id | pág. | prioridad | categoría | texto | problema y propuesta | juicio |
|---|---|---|---|---|---|---|
| M1 | 2 | alta | no definido | maximizes the product of each party's gain | El esfuerzo que entra en el producto de Nash no se dice hasta la p. 7. Decir en la etapa 2 que anticipan el esfuerzo de la etapa 3. | De acuerdo, aplicable. Coincide con L6. |
| M2 | 2 | alta | no definido | which gives the state W_{t+1} | La ley llega en la p. 14. Escribirla en la etapa 5. | Para Jean. Decidiste sin fórmula; con la dinámica ya portada la fórmula tiene lugar (Q1 de la ronda 1, respondida) y la ley de la sección 4 puede citarse. Coincide con L2. |
| M3 | 1 | media | mat | Holmström and Milgrom show ... linear | El resultado es de otro entorno. Decir que es un supuesto. | De acuerdo con la redacción. Coincide con L7. |
| M4 | 1 | baja | notación | discount future payoffs at rate ρ | ρ es un factor. Mover la frase donde se usa. | De acuerdo con "factor". Cambiar la letra de δ no: es la del paper. |
| M5 | 1 | baja | notación | also called the sharing rule, or piece rate | Cuatro nombres para β. | De acuerdo. Coincide con L8. |
| M6 | 2 | alta | mat | y stands for a sufficiently adverse tail realization | Con salida normal no hay peor caso. Enunciar como supuesto y cortar el cuantil. | De acuerdo. Coincide con L4 y L5. |
| M7 | 2 | media | notación | w = w̄ - γ_w W_t | γ y γ_w se parecen; barras con muchos usos. | Para Jean (Q2). |
| M8 | 2 | media | frase confusa | wealth serving as collateral | Quien lee "responsabilidad limitada" espera que la riqueza dé poder al agente. | De acuerdo con avisar del efecto. Ligado a M30. |
| M9 | 2 | alta | no definido | payoff available if negotiations break down permanently | No dice si es de un periodo o de por vida. | Coincide con L3 y M39. Para Jean (Q7). |
| M10 | 2 | baja | repetición | which both parties observe | La etapa 1 lo repite. | De acuerdo. |
| M11 | 3 | baja | corte | Remark 1.1 | Larga para su punto. | Para Jean (Q3). Coincide con L11. |
| M12 | 3 | media | mat | The fixed payment can be adjusted to achieve any division of S^FB | Ignora la responsabilidad limitada. Decir que en este benchmark no hay restricción sobre α. | De acuerdo. |
| M13 | 4 | baja | repetición | Under symmetric information, the optimal arrangement | Repite los tres párrafos anteriores. | De acuerdo. Coincide con L14. |
| M14 | 4 | media | corte | We flag this explicitly because | Dos párrafos de literatura para decir que aquí no hacen falta. | De acuerdo. Coincide con L15. |
| M15 | 4 | baja | frase confusa | subject to the IC constraint | La IC es el propio argmax. | De acuerdo. |
| M16 | 5 | baja | preview | lets every benchmark ... reuse the same two objects | Justificación de notación mirando adelante. | De acuerdo. Coincide con L16. |
| M17 | 5 y 9 | media | notación | Write ν := θ²/k and κ := γσ² for brevity | ν y κ llegan tarde. | De acuerdo. Coincide con L17. |
| M18 | 6 | media | repetición | The slope β^eff in (0,1) is strictly interior | Repite la p. 5. | De acuerdo. Coincide con L18. |
| M19 | 6, 8 y 9 | media | preview | Section 3.1 shows that it is the limit δ → 0 | Referencias hacia adelante. | De acuerdo. Coincide con L20. |
| M20 | 6 y 7 | media | mat | any slack in the participation constraint can be removed by lowering α | El principal diseñador ignora el piso, y Nash lo "anida" como límite δ → 0 solo si el piso no liga. | De acuerdo, para revisión matemática. Verificar el enunciado en la sección 3. |
| M21 | 7 | alta | pérdida de razón | which is the object of interest of the paper | Primera vez que se dice de qué trata. Proponen una frase en la apertura, comprimir 2.1 y 2.2 y añadir un ejemplo con λ distinto de δ. | De acuerdo, repite L21. Hay números de la tesis para un ejemplo (λ cercana a 0.44 contra δ = 0.40 en el calibrado base, según NOTES.md). Pendiente de decisión. |
| M22 | 7 | media | no definido | IR constraints are implicit in the domain of the Nash product | Definir Γ(W) solo con el piso. | De acuerdo. Coincide con L22. |
| M23 | 8 | media | frase confusa | Bargaining power is truly exogenous | Énfasis y preview. | De acuerdo. Coincide con L23. |
| M24 | 8 y 10 | media | notación | Σ_t, Π_s, CE_s, λ_t | Se definen varias veces y el subíndice s parece tiempo. | De acuerdo. Coincide con L24 y L25. |
| M25 | 9 | alta | no definido | the constrained Pareto frontier is strictly concave | La proposición usa β*(W), definida después. | De acuerdo. Coincide con L27. |
| M26 | 9 | media | mat | changing β ... necessarily reduces total surplus | Solo si β se aleja de β^eff. | De acuerdo, aplicable. |
| M27 | 9 y 10 | media | mat | Appendix B uses the proposition as a sufficient condition for uniqueness | El apéndice dice que no afirma unicidad. | Coincide con L30. Alinear el cuerpo con el apéndice cuando se decida Q5. |
| M28 | 10 | media | repetición | In general, λ_t ≠ δ when the constraint binds | Repite p. 8 y p. 9; "history-dependent" es impreciso. | De acuerdo. Coincide con L28 y L29. |
| M29 | 11 y 12 | alta | mat | the condition ... < Σ | La condición (2) es endógena y el caso ν < κ solo está en el apéndice. | Coincide con L32. Para Jean (Q4). |
| M30 | 12 | alta | frase confusa | poorer agents receive more than δ | El resultado central contradice la intuición y no se interpreta. Proponen una frase de intuición y revisar la etiqueta "bargaining power". | De acuerdo, nuevo y central. Para Jean (Q9): ¿la etiqueta se mantiene? |
| M31 | 11 | baja | figura | Figure 2 | Etiquetas encimadas, página casi vacía. | De acuerdo. Coincide con L31. |
| M32 | 12 | media | frase confusa | a third layer of efficiency loss | La proposición tiene dos términos. | De acuerdo. Coincide con L33. |
| M33 | 13 | media | mat | the remaining participation condition ... we maintain this condition | Condición oculta en un paréntesis. | De acuerdo. Coincide con L35. |
| M34 | 13 | media | mat | improve welfare not only by relaxing the constraint | "Welfare" es excedente total y el agente pobre sale perdiendo. | De acuerdo con precisar. |
| M35 | 13 | media | mat | taking β*(W) to be continuous in W | Supuesto en paréntesis. | Coincide con L36. Con Q5. |
| M36 | 14 | alta | mat | so both can infer it | Si la riqueza pública incluye el costo del esfuerzo, W_{t+1} - W_t - w_t revela a_t y rompe el riesgo moral. | Nuevo y serio, para Jean (Q6). La ley es la de la tesis. Arreglo posible: el costo es no monetario y la riqueza solo acumula salarios, pero el CE usa el costo en unidades monetarias. |
| M37 | 14 | media | salto | Spear and Srivastava resolve this | Resuelve un problema que el timing de un periodo ya excluía. | En parte: la historia sí importa porque la riqueza es una variable de trayectoria. Reformular, no cortar. Para Jean. |
| M38 | 14 | media | frase confusa | continuation values | V(W) incluye el pago de hoy; "continuation" confunde. | De acuerdo, aplicable. |
| M39 | 14 y 15 | alta | mat | they receive the outside options | Las barras pasan de pagos de un periodo a valores de por vida. Γ(W) conserva IR de un periodo. | De acuerdo. Es la decisión pendiente de la caja de la v5. Para Jean (Q7). |
| M40 | 15 | alta | mat | govern their payoffs tomorrow | α mueve la riqueza de mañana y deja de ser transferencia pura; no se dice qué se hereda de la sección 3. | Nuevo, para revisión matemática y para Jean (Q8). Se vuelve central en la tesis 3.7. |
| M41 | 15 | alta | mat | constraints that are linear in (α, β) | Falso: la IR contiene D(β), cuadrática. Además (ii) es para cualquier V continua. | De acuerdo, comprobado. Aplicable: decir "continuas", y acotar (ii) a las V de equilibrio. Ya en la caja de la v6, punto 4. |
| M42 | 15 | media | mat | the set of wealth levels at which Γ(W) is nonempty | Con choque normal W' sale de S. | Ya estaba en la caja de la v6, punto 3. |
| M43 | 15 | media | repetición | Conditions 3 and 4 say that (V_P, V_A) is a fixed point | Las condiciones 1 y 2 son tautológicas y el operador repite la condición 4. | En parte: la definición de cuatro condiciones es la de la tesis y se puede mantener. Considerar fundir 1 y 2. Para Jean. |
| M44 | 15 | alta | pérdida de razón | We take this existence as given in what follows | Sin resultado y con una promesa. | De acuerdo. Cortar "in what follows". El cierre se arregla al portar 3.7 y 3.8. |
| M45 | 14 | baja | preview | This section writes that link down | Meta-frase. | De acuerdo, aplicable. |
| M46 | 15 | media | frase confusa | the same functions that define what the parties bargain over today | Hay que releerla. | De acuerdo, aplicable. |
| M47 | 15 | media | frase confusa | which is what the definition models, and not within the period | "X y no Y" ambiguo. | De acuerdo, aplicable. Es la construcción que Jean no quiere. |
| M48 | 15 | baja | notación | Let S denote the set of wealth levels | S ya es el excedente. | De acuerdo, aplicable: otra letra. |
| M49 | 3 a 6 | media | corte | Efficient contracting benchmarks | Cuatro páginas estándar antes del efecto de la riqueza. Comprimir 2.1 y 2.2 y mover 2.3 al inicio de la sección 3. | Para Jean (Q10). Coincide con el hallazgo de estructura S3. |

## Preguntas para Jean

Las preguntas Q2 a Q5 de la lectura 1 siguen vigentes (notación, Observación 1.1, caso ν < κ, unicidad de β*). Nuevas:

6. **Q6, información de la riqueza (M36). Respondida por Jean (2026-12-14): como la tesis, el costo entra en la riqueza pública. Aplicado en la v8, con el Lema 4.1 sobre el esfuerzo.** Si la riqueza es pública y entra el costo del esfuerzo, el principal infiere el esfuerzo de W_{t+1}. ¿El costo se trata como no monetario y la riqueza acumula solo salarios, o se mantiene la ley de la tesis?
7. **Q7, opciones de salida (M9, M39).** ¿Π̄ y CE̅ son valores presentes de la ruptura permanente? Si lo son, hay que redefinir Γ(W) y decir qué es el caso de peso cero.
8. **Q8, papel de α en la dinámica (M40).** Con α en la ley de la riqueza, ¿se conserva el régimen holgado de la sección 3 (β = β^eff, λ = δ) en el problema recursivo?
9. **Q9, interpretación del signo de λ (M30, M8).** ¿Se mantiene "bargaining power" como etiqueta de λ, y se pone la intuición del piso como garantía en el cuerpo?
10. **Q10, estructura (M21, M49).** ¿Movemos el punto del paper a la apertura de la sección 1, comprimimos los benchmarks y ponemos un ejemplo numérico?
