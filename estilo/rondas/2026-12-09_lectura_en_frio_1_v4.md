# Lectura en frío 1, versión 4

- Fecha: 2026-12-09.
- Versión: `borradores/2026-12-09_bargaining_v4_limpio.pdf` (19 pp.). Las páginas son las de ese PDF.
- Lector: un subagente sin la conversación. Recibió el PDF limpio y `estilo/criterios.md`. Una sola pasada, lectura secuencial, sin verificar teoremas. Antes de seguir después de la sección 1 escribió el timing con sus palabras y a dónde cree que va el modelo.
- "Juicio" es mío, cotejado contra el borrador. Nada de esto está aplicado.
- "mat" marca temas de matemática que no se tocan sin decisión de Jean.

## Lo principal

- **El timing se entiende.** El lector reconstruyó las cinco etapas en orden y dijo que solo la riqueza enlaza los periodos. Lo que le falló es otra cosa: no puede calcular los pagos de la etapa 2 porque el modelo no dice que las partes anticipan el esfuerzo de la etapa 3, a*(β) = βθ/k (L6).
- **La razón para leer aparece en la página 7.** Las páginas 1 a 6 son el modelo CARA-normal-lineal estándar. Lo propio del paper, que la riqueza del agente mueve el poder de negociación efectivo, se dice por primera vez en la apertura de la sección 3 (L21). Un lector que no lo sabe pasa cuatro páginas sin saber a dónde va.
- **La etapa 5 promete una dinámica que el paper no desarrolla.** El lector esperaba una ley de movimiento de W, trayectorias y un papel para ρ. W_{t+1} no se vuelve a usar y ρ aparece una sola vez (comprobado, línea del párrafo de preferencias). Las páginas 8 y 10 hablan de "history" y de "wealth accumulation process" sin que exista tal proceso (L1, L2, L29).
- **El párrafo del piso y es el más difícil de la sección 1** (L4, L5).
- **Siguen las promesas a futuro y los previews en las secciones 2 y 3** (L16, L20, L23). Ya estaban anotados como pendientes en la v4.
- **Mucha repetición:** "α es una transferencia pura" tres veces, la derivación de a* tres veces, el trade-off incentivo/riesgo cuatro, λ_t definido tres veces (L14, L15, L18, L19, L24, L28).
- **Un resultado de signo contrario está en el apéndice.** Para ν < κ, λ'(W) > 0 en cierto rango, y el texto principal solo dice "together with the case ν < κ" (L32). Pregunta para Jean.

## Prueba de comprensión de la sección 1

Escrita por el lector al terminar la Observación 1.1.

- **(a) Orden de eventos:** observan W_t; negocian y firman (α_t, β_t) por Nash asimétrico; el agente elige esfuerzo que el principal no observa; se realiza el producto y se paga; la riqueza se actualiza. Correcto.
- **(b) Qué enlaza los periodos:** solo la riqueza del agente, que entra por el piso de responsabilidad limitada. Correcto.
- **(c) A dónde va:** benchmarks, distorsión por responsabilidad limitada y poder de negociación que depende del estado, con una ley de movimiento de W y trayectorias o estado estacionario. Acertó lo primero. Falló lo segundo: el paper termina en estática comparativa y bienestar.
- **(d) Dudas:** de dónde sale a* = βθ/k; qué son Π̄ y CE̅ (constantes o por periodo); para qué sirve ρ; la ley de W_{t+1}; por qué se necesita una constante y si el soporte es no acotado; si el salario puede ser negativo.

**Veredicto del lector:** seguiría hasta la página 3 porque el modelo está limpio, pasaría la sección 2 casi sin leer y solo llegaría a la sección 3 porque ahí por fin aparece la pregunta. Un lector menos obligado soltaría el texto antes.

## Hallazgos

41 hallazgos: 19 altos, 16 medios, 6 bajos. Propuestas abreviadas; el texto completo del lector está en el informe de la sesión.

| id | pág. | prioridad | categoría | texto | problema | propuesta | juicio |
|---|---|---|---|---|---|---|---|
| L1 | 1 | alta | corte | Both parties discount future payoffs at rate | ρ no se usa en 19 páginas. | Cortar ρ, o decir dónde entra. | De acuerdo, comprobado. Depende de la pregunta Q1 (si habrá sección dinámica). |
| L2 | 1 a 3 | alta | no definido | which gives the state W_{t+1} of the next period | El único enlace entre periodos no tiene fórmula y nada posterior usa W_{t+1}. | Escribir la ley de W. | Ya decidido por Jean: etapa 5 sin fórmula. El costo es real (Q1). |
| L3 | 2 | alta | no definido | the payoff available if negotiations break down permanently | No dice si Π̄ y CE̅ son constantes ni por periodo. | Decir que son constantes de un periodo. | De acuerdo. Hay que confirmar con Jean qué son en el código del modelo. |
| L4 | 2 | alta | frase confusa | holds for all output realizations | Promete todas las realizaciones y luego admite soporte no acotado. | Invertir: soporte no acotado, luego un nivel adverso fijo y. | De acuerdo. Texto heredado del original. |
| L5 | 2 | alta | repetición, corte | it would shift with a_t^* | Tres párrafos sobre y antes de ver para qué sirve. | Tres frases. | De acuerdo con recortar. No mover la justificación fuera sin decidir. |
| L6 | 3 | alta | no definido | The contract maximizes the product of each party's gain | CE y Π dependen de a_t (etapa 3) y no se dice que las partes lo anticipan. | En la etapa 2, decir que anticipan el esfuerzo de la etapa 3. | De acuerdo, aplicable. Es el hallazgo que más toca el timing. |
| L7 | 1 | media | salto, mat | We therefore restrict attention to contracts of the form | La linealidad de Holmström-Milgrom no se sigue con piso de salario. | Restringir a contratos lineales sin "therefore". | De acuerdo. |
| L8 | 1 | media | notación | also called the sharing rule, or piece rate | Cinco nombres para β. | Un nombre. | De acuerdo. |
| L9 | 2 | media | notación | γ_w ≥ 0 governs how the constraint relaxes | γ_w se parece a γ; w̄ y w_t comparten letra. | Renombrar. | Para Jean (Q2). |
| L10 | 1 a 6 | media | notación | A risk-neutral principal (he) and a risk-averse agent (she) | El subíndice t está en todo y solo W lo necesita. | Declarar que se omite t dentro del periodo. | Para Jean (Q2). |
| L11 | 3 | media | corte | Why timing rules out interim renegotiation | Observación que defiende una decisión antes de saber qué hace β. | Moverla o cortarla. | Para Jean (Q3). |
| L12 | 3 | media | repetición | In stage 2 the parties choose the contract by asymmetric Nash bargaining | El producto de Nash se escribe en las páginas 3 y 7. | Dejar la fórmula completa una vez. | De acuerdo. |
| L13 | 3 | baja | título | Efficient contracting benchmarks | El principal diseñador no es eficiente en ese sentido. | Titular "Benchmarks". | De acuerdo. |
| L14 | 3 y 4 | media | repetición | Under symmetric information, the optimal arrangement achieves first-best | La página 4 repite la derivación de la 3. | Cortar el resumen. | De acuerdo. |
| L15 | 4 y 5 | alta | repetición, corte | We flag this explicitly because it is the point in the model | Dos párrafos de enfoque de primer orden para decir que aquí no hacen falta; a* se deriva tres veces. | Una frase y mover las citas a una nota. | De acuerdo. Coincide en parte con S4. |
| L16 | 5 | alta | preview | Keeping them as named functions | Preview y comentario sobre la propia notación. | Cortar. | De acuerdo. |
| L17 | 5 y 9 | media | notación | Write ν := θ²/k and κ := γσ² for brevity | ν y κ llegan tarde y se redefinen en el apéndice. | Definirlos en 2.2 con C y D. | De acuerdo. |
| L18 | 5 y 6 | media | repetición | Effort is strictly below the first-best level | El mensaje se repite cuatro veces. | Dejarlo una vez. | De acuerdo. |
| L19 | 2, 4 y 6 | media | repetición | The fixed payment α_t remains a free variable | La idea de transferencia pura aparece tres veces. | Dejarla en la página 2. | De acuerdo. |
| L20 | 6 | alta | preview | Section 3.1 shows that it is the limit δ → 0 | Promesa a futuro. | Cortar en 2.3. | De acuerdo. Ya estaba en la lista de pendientes. |
| L21 | 7 | alta | pérdida de razón | which is the object of interest of the paper | Primera vez que se dice de qué trata el paper. | Decirlo en el párrafo llano de la sección 1: el piso de salario depende de la riqueza y la pregunta es cómo eso cambia el reparto. | De acuerdo. Es el hallazgo central de la ronda y toca la prioridad que fijaste. |
| L22 | 7 | alta | frase confusa | The agent's problem is governed by three standard constraints | Es el problema de negociación; IC e IR están incorporadas. | Escribir el conjunto factible. | De acuerdo. |
| L23 | 8 | alta | preview | the paper's central object of interest from here on | Preview y relleno. | Cortar. | De acuerdo. |
| L24 | 8, 10 y 12 | media | repetición | λ_t := (CE_t − CE̅)/Σ_t = δ | λ_t se define tres veces. | Una definición. | De acuerdo. |
| L25 | 8 y 10 | media | notación | Σ_t := (CE_t − CE̅) + (Π_t − Π̄) | Π_s y CE_s se parecen a Π_t y CE_t. | Renombrar los excedentes netos. | Para Jean (Q2). |
| L26 | 9 | media | notación | w̄ − γ_w W̄ = α*_t + β^eff y | W̄ comparte barra con w̄, Π̄, CE̅. | Usar sombrero. | No aplicable: la convención del proyecto usa barra y sombrero para umbrales. Dejar. |
| L27 | 9 | alta | no definido | this segment contains the equilibrium slope β*(W) | La proposición usa β*(W) antes de definirla. | Definirla antes y decir ν ≥ κ en palabras. | De acuerdo. Apoya la decisión Q3 de la ronda de estructura. |
| L28 | 10 | alta | repetición | In general, λ_t ≠ δ when the constraint binds | Repite 3.1, 3.3 y la figura 2. | Cortar el párrafo. | De acuerdo. |
| L29 | 10 | alta | afirmación de más | makes bargaining outcomes history-dependent | No hay historia sin ley de W. | Decir "depende del estado W_t". | De acuerdo, comprobado (también "regardless of wealth, history" en 3.1). Aplicable ya. |
| L30 | 10 y 16 | alta | mat | which implicitly defines the equilibrium slope β*_t | El apéndice B no prueba unicidad. | Decir que β* es la raíz que Nash selecciona, o probar unicidad. | Para Jean (Q5). Se suma a la bandera previa sobre β*(W). |
| L31 | 10 y 11 | baja | figura | Figure 2 | N^bind, N^slack y d solo en la figura; etiquetas encimadas. | Definir d y separar etiquetas. | De acuerdo. |
| L32 | 12 | alta | mat | The proof is in Appendix C, together with the case ν < κ | El caso ν < κ tiene signo contrario y vive solo en el apéndice; la condición (2) es endógena. | Subir el caso al texto y dar condición sobre primitivas. | Para Jean (Q4). |
| L33 | 12 | alta | frase confusa | a third layer of efficiency loss | "Third layer" no coincide con la proposición 3.3, que tiene dos términos. | "Una segunda fuente de pérdida". | De acuerdo, comprobado en el borrador. |
| L34 | 12 | baja | notación | Let Δ(W) := S^eff − S(β*(W)) | Notación nueva en el enunciado. | Definirla antes. | De acuerdo. |
| L35 | 13 | media | frase confusa | was imposed in Section 3; we maintain this condition | No dice qué condición ni dónde. | Escribir la condición. | De acuerdo. |
| L36 | 13 | baja | mat | taking β*(W) to be continuous in W | Supuesto entre paréntesis. | Resolver con L30. | Ya en la bandera previa. |
| L37 | 14 | media | corte | cannot be established simply by claiming C and D are both concave | Responde a una objeción que el lector no vio. | Cortar. | De acuerdo. |
| L38 | 15 | alta | mat | Assumption B.1 (Regularity of the binding-regime bracket) | Supuesto necesario solo en el apéndice. | Subirlo a 3.3 en prosa. | Para Jean (Q5). |
| L39 | 15 y 16 | media | corte | proved directly here rather than cited | Justificación meta. | Cortar. | De acuerdo. |
| L40 | 15 | baja | repetición | Lemma B.1 (Boundedness of the equilibrium slope) | El lema repite el supuesto. | Enunciar solo la conclusión. | De acuerdo. |
| L41 | 17 | baja | mat | since ∂G/∂β = SOC < 0 at the Nash optimum | Sin unicidad no hay garantía de SOC < 0. | Verificar con L30. | Con Q5. |

## Preguntas para Jean

1. **Q1, dinámica. Respondida por Jean (2026-12-09): sí habrá dinámica.** Falta portar de `borradores/jean_thesis.pdf` las secciones 3.5 a 3.8 y la sección 4. Pregunta original: ¿Este paper tiene una sección dinámica? Si no, ρ sobra y la etapa 5 y las frases sobre historia deben irse. Si sí, la etapa 5 necesita su ley de W. El lector esperaba la dinámica por la etapa 5.
2. **Q2, notación.** ¿Renombramos γ_w y w̄, omitimos el subíndice t dentro del periodo y renombramos Π_s y CE_s?
3. **Q3, Observación 1.1.** ¿La dejamos en el modelo o la movemos a después del resultado principal?
4. **Q4, caso ν < κ.** ¿Sube al cuerpo el resultado de signo contrario?
5. **Q5, β*(W).** ¿Probamos unicidad o acotamos el resultado a la raíz que selecciona Nash? Incluye subir el supuesto B.1 y la continuidad.
