# Lectura en frío 4 y auditoría de la prueba, versión 10

Fecha: 2026-12-14. Lector sin la conversación, una pasada, sobre `borradores/2026-12-14_bargaining_v10_limpio.pdf` (6 pp.). Intentó romper la prueba del Teorema 1 con contraejemplos.

## Cotejo hecho después del informe

- Teorema 1: la prueba resiste según el lector. Sin contraejemplos en sus sorteos.
- M1 (el tramo curvo no se alarga, se traslada): confirmado. Sobre el piso, subir w suma a g_A y resta a g_P la misma cantidad. La frase del pie de la Figura 1 es falsa.
- M2 (el tramo curvo tiene un final, beta_P = max{0,(nu-b)/(2nu)}): confirmado. La frase "below one on the rest of the stretch" es falsa sin ese final.
- M4: confirmado que en la calibración no hay acuerdo si W <= -1.5.
- Participación contra dinero en la Figura 2: confirmado. La ganancia pasa de 0.085 (W=0.93) a 0.072 (W=-1) mientras la fracción sube de 0.40 a 0.58.
- Cita de Ohlendorf y Schmitz: mal elegida. El artículo trata riesgo moral repetido con agente neutral al riesgo. La referencia para renegociar después del esfuerzo es Fudenberg y Tirole (1990), Econometrica 58(6), 1279-1319 (verificado en el resumen). La cita está también en `bargainigpower_draft.tex`.
- Prueba corta (el piso mueve el punto de desacuerdo sobre un conjunto fijo): revisada a mano. Con alpha = w + alpha_0 y alpha_0 >= beta b el conjunto no depende de la riqueza, y la monotonía sale de la condición de primer orden sin separar por el signo de M. No está escrita todavía en ningún borrador.

## Informe del lector

## 1. Errores matemáticos

El enunciado y la prueba del Teorema 1 resistieron. Los errores están en el texto que rodea el teorema. Orden por gravedad.

**M1. Figura 1, p. 3: "A poorer agent has a higher floor, a larger g_A^e(W) and a longer curved stretch."** La parte del tramo curvo es falsa.
- Por qué: sobre el piso, g_A(β;w) = g_A(β;0) + w y g_P(β;w) = g_P(β;0) - w. El tramo curvo se traslada en la dirección (1,-1) sin cambiar de largo. Lo visible en el cuadrante positivo primero crece y después se acorta hasta cero.
- Contraejemplo: ν=2, κ=1, b=0.5, outside options cero. Largo visible en g_A: 0.256 con w=-0.3; 0.298 con w=0; 0.197 con w=0.2; 0 con w=0.3.
- Corrección: "A poorer agent has a higher floor: the curved stretch slides down and to the right along the line of slope -1, and g_A^e(W) moves right."
- Además, la figura dibujada supone 0 < g_A^e(W) < Σ. Con g_A^e <= 0 toda la frontera visible es recta y con g_A^e >= Σ es toda curva.

**M2. pp. 2-3: "It equals one at β^e and is below one on the rest of the stretch: taking a unit from her gives him less than a unit".** El texto nunca dice dónde termina el tramo, y "todo lo demás" incluye puntos donde quitarle a ella también le quita a él.
- El tramo de frontera termina en β_P = max{0, (ν-b)/(2ν)}, el contrato preferido por el principal. Más allá m < 0.
- Contraejemplo con M>0: ν=2, κ=1, b=0.5, β=0.2 da m = -1 (β_P = 0.375).
- Contraejemplo con M<0: ν=1, κ=3, b=0.2, β=0.5 da m = -0.25 (β_P = 0.4).
- "To give her less than that" tiene un límite: si g_A(β_P) > 0, ella recibe al menos esa cantidad para cualquier δ. Ese dato es interesante y falta. La Figura 1 dibuja el extremo izquierdo sin explicarlo.
- Corrección: definir β_P, decir que m está en [0,1] entre β_P y β^e, y que en β_P la frontera se acaba con m=0 (o con m = 1-ν/b si β_P=0). La Sección 2 escribe m>0; en el extremo vale m>=0.
- El Teorema 1 queda intacto, porque en la solución m = δ g_P/((1-δ) g_A) > 0.

**M3. p. 1: "a floor below which her pay cannot fall".** La afirmación es más fuerte que el modelo. Con y normal, α+βy cae por debajo de w(W) con probabilidad positiva para todo β>0, y la p. 2 lo admite ("this does not bound her pay in every realization"). La restricción del modelo es α - βb >= w.
- Corrección: "a floor on what she is paid in the worst case the contract covers".

**M4. Sección 5, p. 4: falta una pieza del proceso.** No se dice qué pasa con W cuando no hay acuerdo, y λ_t no existe en ese caso.
- El texto tampoco dice que el acuerdo falla para un agente suficientemente pobre. En la calibración de la Figura 2 hay acuerdo si y solo si W > -1.5.
- "the floor never binds again": partiendo por encima de W̄ el piso nunca ató, así que sobra "again".

**Hipótesis más fuerte que lo necesario: M ≠ 0.** Con M=0 se tiene β* = β^e y λ = g_A^e(W)/Σ, que es mayor que δ bajo W̄, estrictamente decreciente y tiende a δ (comprobado numéricamente). Solo el inciso 1 usa M≠0. Se puede quitar la hipótesis y escribir "β^e - β*(W) has the sign of M". La Proposición 1 no cubre ese caso (solución en esquina), así que requiere una línea aparte.

### Pasos correctos pero mal justificados

- **"g_A'<0 there, which with M≠0 implies g_P'<0".** El signo de g_P' no depende de g_A'. Basta s[ν(2β-1)+b] = |M|/(ν+κ) + 2ν(τ-τ^e) > 0 para todo τ>τ^e.
- **"g_P'<0 above that point too, and there B is strictly decreasing".** Vale donde g_P>0, que es un intervalo. La existencia del cero viene del maximizador interior y conviene decirlo.
- **"In either case τ*<τ^e".** Falta el caso g_P(β^e) <= 0: el maximizador tiene g_P>0 y g_P decrece desde ahí, luego está a la izquierda de τ^e.
- **Límites cuando W -> W̄.** Falta una frase de continuidad del cero (B_τ<0 y función implícita).
- **"strictly decreasing in W".** Supone que los W con acuerdo forman un intervalo. Es cierto: es la unión, sobre un intervalo de β, de intervalos abiertos en w que varían continuamente.
- **Proposición 2.** Los incrementos son i.i.d. solo mientras W sigue sobre W̄. Hay que definir la caminata auxiliar con contrato constante y notar que en el evento "nunca baja de W̄" coincide con W_t.
- **Figura 1.** La concavidad estricta se afirma y no se prueba. Una línea basta: dm/dg_A = M/(g_A'(β))^3 > 0 en ambos signos. También falta decir que los dos tramos se empalman con la misma pendiente, que es lo que permite usar la Proposición 1.
- **Corolario 1.** Hereda las hipótesis del Teorema 1 y no las menciona.

### Lo que verifiqué y está bien

- Fórmulas de CE, Π, S, β^e, piso, g_A, g_P, m(β), m'(β) = M/(g_A')^2, W̄, Corolario 1 y ley de la riqueza.
- Proposición 1.
- Teorema 1: compacidad, β*>0, β*<1, que el piso ata, la reducción a τ<=τ^e en ambos signos de M, unicidad del cero de B, monotonicidad y límites.
- Ejemplo de la sección 4: w=-1.322 da λ=0.500 y g_A=0.233; w=-0.27 da λ=0.771 y g_A=0.063. La ganancia no es monótona en el camino (0.239 en w=-1).
- Figura 2: β^e=0.847, W̄=0.931, λ(-1)=0.577.

Pruebas numéricas, sin ningún contraejemplo:
- 20 000 sorteos con 10 pisos cada uno, por búsqueda directa en β, incluyendo |M| cerca de cero, M<0, δ entre 0.0001 y 0.9999 y outside options hasta 99.9% del excedente. Aparecieron 23 violaciones de monotonía del orden de 1e-6 junto al umbral, que desaparecen a 50 dígitos.
- 1 500 sorteos a 50 dígitos usando la condición de primer orden.
- 60 sorteos con búsqueda en (α,β) a la vez, que nunca superó al solver.

### Trivial o ya conocido

- La Proposición 1 es la condición de primer orden de Nash asimétrico con utilidad no transferible. La recuerdo como material de libro de texto (Muthoo 1999); no lo verifiqué.
- λ >= δ sale en dos líneas y sin parametrización. Subir α respeta el piso y pasa dinero uno a uno, luego F(g_A+h) >= F(g_A) - h, m <= 1 y la Proposición 1 da el resultado.
- La monotonía también es general. Con α = w + α_0, la restricción α_0 >= βb no depende de w. El piso equivale a mover el punto de desacuerdo a (CE̅ - w, Π̅ + w) sobre un conjunto fijo. El teorema es estática comparativa de Nash al mover ese punto en dirección de pendiente -1. Esta formulación acortaría la prueba.
- El hecho cualitativo (responsabilidad limitada da renta por encima del peso) era esperable. De memoria y sin verificar, lo cercano es Pitchford (1998), Demougin y Helm (2006), Balkenborg (2001), Banerjee, Gertler y Ghatak (2002) y Dittrich y Städter (2015). No recuerdo un paper con la versión CARA y el signo de M, pero eso no permite afirmar que sea nuevo.
- La cita de Ohlendorf y Schmitz me parece mal elegida: la recuerdo sobre riesgo moral repetido con agente neutral al riesgo. Para renegociar después del esfuerzo con agente averso al riesgo, la referencia usual es Fudenberg y Tirole (1990). Verificar.

## 2. Lo que no cuadra o frena la lectura

**Dónde me pierdo o me aburro.** La página 1 y el párrafo "The floor limits the fixed payment from below only" son lo mejor. Me freno en el párrafo del piso (p. 2), donde aparece y̲ sin sentido económico. Me pierdo en M (p. 3). Me aburro después del Teorema 1, donde se repite la explicación ya leída, y en la Sección 5, que se siente añadida.

En orden de gravedad:

1. **Participación contra dinero.** "The floor hands her more than her weight would" suena a más dinero. En la Figura 2, al pasar de W̄ a W=-1 su participación sube de 0.40 a 0.58 y su ganancia baja de 0.085 a 0.072. En el borde inferior (W -> -1.5) λ tiende a 1 mientras las dos ganancias tienden a 0. El paper llama la atención sobre λ y debe decir pronto que λ alta convive con una agente peor. Propuesta: poner esa frase con los números de la Figura 2 justo después del teorema y borrar la segunda calibración (ν=2, κ=1, b=2).
2. **M no tiene sentido económico.** Propuesta: "On the floor a steeper slope has two effects on her: it adds risk and it raises the fixed payment she is owed, βb. M>0 means that at β^e the second dominates, so the principal takes money back by lowering the slope."
3. **Relación entre las secciones 2, 3 y 4.** La 2 a la 3 se entiende. La 3 a la 4 obliga a releer: el teorema está escrito en (β, λ, W), nunca nombra F, y la Proposición 1 solo aparece dentro de la prueba. Propuesta: cerrar la Sección 3 con "Money moves one for one from him to her and only in that direction, so m<=1 everywhere and, by Proposition 1, λ>=δ. What remains is when the inequality is strict and how it moves with wealth." El teorema queda con un trabajo visible.
4. **La dinámica agrega poco.** La Proposición 2 es una caminata aleatoria con deriva positiva, y el contenido lo pone el supuesto de negociación miope. Ese supuesto pesa: en la Figura 2 su ganancia por periodo llega a 0.088 cerca de W=0.15, contra 0.085 cuando es rica, así que una agente previsora tendría razones para cuidar W. Propuesta: cortar la sección, o dejarla como observación de un párrafo con el supuesto de miopía a la vista y el caso sin acuerdo definido. Un resultado que sí agregaría sería qué pasa partiendo desde abajo de W̄.
5. **Periodo, timing y outside options.** "A period runs in five stages" llega sin haber dicho que la relación se repite, y la etapa 5 no sirve hasta la Sección 5. No se dice si las outside options son por periodo, si dependen de W (se supone que no) ni qué recibe W sin acuerdo. Propuesta: cuatro etapas en la Sección 3 sin la palabra "period"; la repetición, la actualización de W y el desacuerdo van en la Sección 5.
6. **Definiciones que faltan o llegan tarde.** "Nash contract", β*(W) y λ(W) aparecen dentro del teorema sin definición. g_A^e(W) y g_A(β^e) nombran lo mismo. La condición para que exista acuerdo nunca se da.
7. **Dos calibraciones seguidas** con parametrizaciones distintas (ν, κ en una; θ, k, γ, σ en la otra), la primera en w y la segunda en W.
8. **El párrafo de literatura** corta entre la Figura 2 y la Sección 5. Mejor al final, o inmediatamente después del teorema.
9. **Repetición.** "Una unidad que se le quita le da a él menos de una" está en la p. 1, al final de la Sección 3 y bajo el teorema.

## 3. Respuestas de la página 1

Escritas antes de leer el resto.

- **(a) La pregunta.** Cuando no se puede pasar dinero libremente (piso de pago a un agente averso al riesgo), qué fracción λ de las ganancias obtiene el agente comparada con su peso δ.
- **(b) La respuesta que promete.** λ > δ siempre que el piso ata; el exceso desaparece cuando ella es más rica y el piso cae.
- **(c) Por qué sería cierta.** La identidad λ/(1-λ) = δ/(1-δ) · 1/m. El piso le da más que su peso, y el principal solo lo recupera alejando incentivos de los eficientes, lo que cuesta a ella más de lo que le da a él (m<1).
- **(d) Qué no me cuadra.** La frase clave "which costs her more than it gives him" llega sin mecanismo. No se dice por qué un piso le da más (falta que el principal no puede extraer esa renta con el pago fijo). No se dice por qué la riqueza baja el piso. El piso limita el dinero en una sola dirección y la página no lo subraya. La identidad de la Proposición 1 parece de manual: el interés depende de que m<1 se demuestre.
- **(e) Seguiría.** Sí: la pregunta es clara y la identidad es limpia. Sigo para ver si m<1 se demuestra o se asume.

## 4. Hallazgos de escritura

| id | p. | prioridad | texto citado | problema | propuesta |
|---|---|---|---|---|---|
| E1 | 1 | alta | "a floor below which her pay cannot fall" | El modelo no lo garantiza (M3) | "a floor on her pay in the worst case the contract covers" |
| E2 | 3 | alta | "and a longer curved stretch" | Falso (M1) | "the curved stretch slides to the right along the line of slope -1" |
| E3 | 3 | alta | "below one on the rest of the stretch" | El tramo no tiene final (M2) | "between β^e and β_P := max{0,(ν-b)/(2ν)}, where the frontier ends, it lies between zero and one" |
| E4 | 3 | alta | "Let M := ν(ν-κ)+b(ν+κ)." | Letra nueva sin sentido económico | Usar el signo de (ν-κ)β^e+b, "what a steeper slope on the floor does to her at β^e" |
| E5 | 3 | alta | "The Nash contract is unique." | "Nash contract", β*(W), λ(W) sin definir | Antes del teorema: "Call the maximizer in stage 2 the Nash contract, with slope β*(W) and share λ(W)." |
| E6 | 1 | media | "hands her more than her weight would" | Confunde participación con dinero | "hands her a larger share than her weight would" |
| E7 | 1 | media | "which costs her more than it gives him" | Comparación sin unidades | "and each unit this takes from her gives him less than a unit" |
| E8 | 1 | media | "as she becomes wealthier and the floor drops" | No se ha dicho que la riqueza mueve el piso | "The floor is lower the richer she is, so the excess disappears as she gains wealth." |
| E9 | 2 | media | "We impose it at a fixed adverse output level" | No se sabe qué es ni por qué | "The contract covers outputs down to -b<0, and pay at that output cannot fall below the floor." |
| E10 | 2 | media | "A period runs in five stages." | "Period" sin repetición anunciada | "The relationship runs in four stages." |
| E11 | 2 | baja | γ y γ_w; M y m; S, Σ y s; w̄ y W̄ | Letras casi iguales | w(W) = w_0 - φW; eliminar M (E4) |
| E12 | 3 | baja | "Figure 1 draws the whole frontier." | Frase vacía, y la figura omite el final | Borrar y citar "(Figure 1)" |
| E13 | 3 | media | "to the left the floor binds and the frontier is strictly concave" | Falta el empalme suave | Añadir "The two pieces join with the same slope." |
| E14 | 3 | media | "A poor agent has a high floor. At the efficient slope..." | Tercera vez de la misma explicación | Dejar solo lo nuevo: la riqueza y la participación contra ganancia |
| E15 | 4 | media | "Take ν=2, κ=1, b=2" | Segunda calibración innecesaria | "In Figure 2, from W=0.93 to W=-1 her share rises from 0.40 to 0.58 while her gain falls from 0.085 to 0.072." |
| E16 | 4 | baja | "Here the agent is risk averse, her floor moves with wealth, and the theorem compares" | La contribución suena a lista de diferencias | Decir qué se aprende que Demougin y Helm no dan |
| E17 | 4 | media | "The theorem takes wealth as given, and wealth is what the agent accumulates." | La frase no conecta las dos ideas | "Her pay changes her wealth, and her wealth changes the next contract." |
| E18 | 4 | media | "the floor never binds again" | Antes no ató | "the floor never binds" |
| E19 | 2 | baja | "Once effort is sunk both would prefer β=0" | Falta la compensación en α | "both would gain by replacing the slope with a suitable fixed payment" |
| E20 | 1 | baja | "bargaining power" y dos fechas | Título en minúscula y fecha repetida | "Bargaining Power" y una sola fecha |

## 5. Veredicto

La prueba del Teorema 1 es correcta: no encontré contraejemplo en ningún régimen, y lo que falta son frases de justificación. Antes de circular hay que corregir dos afirmaciones falsas sobre la frontera (el largo del tramo curvo y m<1 sin final de tramo) y la descripción del piso en la p. 1. El resultado es limpio pero esperable, porque λ>=δ se sigue en dos líneas de que el dinero solo pasa libremente en una dirección; lo propio del paper está en la estática comparativa con la riqueza, que admite una prueba más general. La secuencia de las páginas 1 a 3 invita a leer, y la Sección 5 tal como está le resta.

Scripts de verificación: `/private/tmp/claude-501/s/737054773149/scratchpad/coldread4/num/`
