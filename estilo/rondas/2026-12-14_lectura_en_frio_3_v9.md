# Lectura en frío 3, versión 9

Fecha: 2026-12-14. Lector sin la conversación, una pasada, sobre `borradores/2026-12-14_bargaining_v9_limpio.pdf` (23 pp.).

## Cotejo hecho después del informe

- Punto 1 (la condición (2) sobra): confirmado. Con la identidad de Nash la prueba cubre todo M distinto de cero; probado en 300 juegos de parámetros con M>0 y 300 con M<0 sin violaciones. Está en `borradores/2026-12-14_esqueleto_v1.tex`, Teorema 1.
- Punto 4 (fracción contra nivel): el ejemplo reproduce (fracción de 0.50 a 0.77, ganancia de 0.233 a 0.063).
- Punto 8 (último párrafo del apéndice C falso): confirmado con su contraejemplo. La frase está también en `bargainigpower_draft.tex`, sin corregir.
- Punto 2 (frase de la página 10): la frase está en v9 y en `bargainigpower_draft.tex`, sin corregir.
- Los demás puntos no se han cotejado.

## Informe del lector

Notación de este informe: nu = theta^2/k, kappa = gamma sigma^2, m = |y barra inferior|, w = piso, p y q = excedentes del principal y de la agente, s = CE'/(-Pi').

Lo más importante: la Proposición 3.2 es circular tal como está, pero el resultado es verdadero sin la condición (2) y para todo nu y kappa. La prueba cabe en pocas líneas (punto 1).

## 1. Lo que no cuadra (de más grave a menos grave)

**1. mat. La Proposición 3.2 supone lo que quiere probar.**
"Whenever (2) holds ... lambda'(W_t) < 0". El apéndice C dice que "condition (2) is exactly the statement" de que d lambda / dw > 0. La proposición queda en "si lambda baja con la riqueza, lambda baja con la riqueza", y el resultado de la página 1 no está establecido.

Se arregla a favor del paper. Con el piso activo, la condición de primer orden da lambda/(1-lambda) = [delta/(1-delta)] s. Entonces lambda > delta si y solo si s > 1.
- En beta^eff se tiene CE' = -Pi' = c = m + (nu-kappa) beta^eff. La derivada del log del producto de Nash es c [delta/q - (1-delta)/p].
- En el umbral q/p = delta/(1-delta). Un piso más alto sube q y baja p, así que q/p > delta/(1-delta).
- Si c > 0, beta* < beta^eff, S'(beta*) > 0 y s > 1. Si c < 0, beta* > beta^eff, S'(beta*) < 0 y otra vez s > 1.

Monotonicidad: con h definido por Pi'/p = -delta h y A = -SOC > 0,
d lambda / dw = [2 nu (1-delta)/p - delta (nu-kappa)/q] / (A Sigma).
Si kappa >= nu es positivo a la vista. Si nu > kappa es positivo porque q/p > delta/(1-delta) y 2 nu > nu - kappa. Es decir, (2) se cumple siempre.

A > 0 sale de que log p y log q son cóncavos (para nu > kappa usando w < CE barra, que está en B.1). Un chequeo numérico con parámetros al azar (41 649 puntos) no encontró lambda <= delta ni una violación de (2).

Qué cambiar: quitar (2) y el supuesto nu >= kappa, enunciar "en el régimen activo lambda > delta y decrece con W", y cambiar "can end up with more" por "ends up with more".

**2. mat. La página 10 dice lo contrario de lo que pasa en el equilibrio.**
"changing beta_t to give more to the agent necessarily reduces total surplus". Con nu >= kappa, beta* < beta^eff. Subir beta desde beta* le da más a la agente y **aumenta** el excedente total. Lo que destruye excedente es quitarle a ella (bajar beta). Esta es la dirección que explica lambda > delta, así que la frase invierte el mecanismo.
Propuesta: "taking surplus back from the agent requires lowering beta_t below its efficient level, which destroys surplus: she loses more than the principal gains."

**3. mat. El resultado anunciado es de un problema estático, y el modelo descrito es dinámico.**
La página 1 describe el lazo de la riqueza, la página 2 dice que las partes descuentan el futuro y la sección 4 dice que lo toman en cuenta al negociar. Las secciones 2 y 3 lo ignoran.
En la Definición 4.1, alpha deja de ser una transferencia pura porque mueve W'. La condición de primer orden en alpha es (1-delta)(1 - rho E V_P')/p = delta (1 + rho E V_A')/q. La parte es delta solo si E V_A' = -E V_P'. Así, "cuando el piso no muerde, su parte es su peso" en general es falso en el modelo recursivo. Además W' tiene ruido normal, de modo que desde cualquier W se puede caer bajo el umbral y los valores dependen de W en todas partes.
La sección 4 no entrega ningún resultado (define y supone existencia, Supuesto 4.2). Hoy el lazo de la figura no interviene en lo que anuncia la página 1.
Hay que decidir: (a) presentar un modelo de un periodo, con la riqueza como comparativa estática y la dinámica como extensión; (b) suponer partes miopes y decirlo; o (c) probar el resultado para el equilibrio recursivo.

**4. "Más parte" no significa que le vaya mejor, y "poder de negociación" describe mal lo medido.**
lambda es una fracción de un excedente que se achica. Los pesos no cambian. lambda/(1-lambda) es delta/(1-delta) multiplicado por la tasa local de intercambio s.
Con nu >= kappa y beta < beta^eff, subir el piso en dw desplaza la frontera hacia adentro en (s-1) dw: la agente pobre negocia sobre un conjunto contenido en el de la rica. Su excedente en nivel puede caer mientras su fracción sube.
Ejemplo (nu=2, kappa=1, m=2, delta=0.5, CE barra=0, Pi barra=0.2):

| piso w | excedente agente q | excedente total | lambda |
|---|---|---|---|
| -1.32 (umbral) | 0.233 | 0.467 | 0.50 |
| -1.07 | 0.240 | 0.454 | 0.53 |
| -0.27 | 0.065 | 0.085 | 0.77 |

La más pobre tiene el 77 por ciento de casi nada. Decidir si el objeto del paper es la fracción o el pago. Si es la fracción, la página 1 debe decir que puede subir mientras el pago cae. Si se quiere decir "le va mejor", eso es cierto cerca del umbral y falso en general.

**5. mat. El piso no es un piso, y es lo que mueve el resultado.**
"The agent cannot be paid below a floor." Con producto normal y beta > 0, el salario cae bajo w con probabilidad positiva. La página 3 lo admite ("a sufficiently adverse tail realization rather than a true infimum"). La restricción efectiva es alpha >= w + beta m: un impuesto a la pendiente, gobernado por un parámetro m sin contenido observable. m entra en CE' = (nu-kappa) beta + m y en el umbral.
Además, "We therefore restrict attention to linear contracts" se apoya en Holmström y Milgrom, cuyo resultado no cubre la responsabilidad limitada.
Decidir: ruido acotado (piso verdadero), o presentar la linealidad y el peor caso y barra inferior como supuestos, y decir en la página 1 que el piso es sobre el pago en un peor escenario fijado.

**6. mat. El mismo ingreso se cuenta dos veces y nadie consume.**
La utilidad del periodo es u(w - c) (página 2) y además w - c se acumula íntegro en W (ecuación 3). Si lo consume no puede ahorrarlo. En el modelo la riqueza solo sirve para bajarle el piso: ser rica solo perjudica (el Lema 4.1 lo reconoce, "continuation value may fall with wealth"). Decidir qué es W (colateral, ahorro con consumo, capacidad de pérdida) y dónde entra en las preferencias.

**7. mat. El problema recursivo de la sección 4 está mal planteado en cuatro puntos.**
- Pi barra y CE barra son pagos por periodo en la sección 3 y se restan de valores presentes V^c en la Definición 4.1. Las unidades no coinciden.
- Gamma(W) "of Section 3" incluye la participación estática Pi_t >= Pi barra y CE_t >= CE barra. La participación relevante es sobre V^c.
- El Supuesto 4.1(ii) pide cuasiconcavidad "for any continuous value functions V_P and V_A". Con V continuas arbitrarias (por ejemplo, oscilantes de gran amplitud) no puede cumplirse. Hay que restringir la clase o suponerlo solo en el equilibrio.
- V está definida en S, pero W' = ... + beta sigma epsilon sale de S con probabilidad positiva. No se dice qué pasa cuando Gamma(W') es vacío.

Menores: CE + rho E V_A(W') suma un equivalente cierto con una esperanza lineal del futuro, y eso no se deriva de las preferencias CARA. rho es un factor de descuento, no una tasa.

**8. mat. El último párrafo del apéndice C es falso.**
"the opposite conclusion, lambda'(W_t) > 0, holds on the complementary range ... flips the sign of every step above". Cuando CE' < 0 cambian de signo tanto d beta*/dw como CE', y su producto conserva el signo. lambda sigue bajando con W (punto 1).
Contraejemplo que cumple B.1: nu=2, kappa=6.8, m=0.8, delta=0.1, Pi barra=CE barra=0. Con w de -0.035 a -0.001, beta* va de 0.228 a 0.255 (mayor que beta barra = 0.167, CE' < 0) y lambda **sube** de 0.10 a 0.21 con el piso, o sea baja con la riqueza.

**9. La página 1 explica por qué la parte difiere del peso, pero no por qué es mayor.**
"which also changes how much surplus there is, and a poorer agent can end up with more". El "and" no es una razón. Falta decir que quitarle a ella cuesta excedente. Falta decir también que con el piso activo el pago fijo se mueve con la pendiente (alpha = w + beta m), no queda constante.
Propuesta: "When it binds, the floor hands her more than that. The only way to take it back is to lower her share of output, which destroys surplus: she loses more than the principal gains. Bargaining therefore stops early, and she keeps more of the gains than her weight."

**10. mat. Unicidad: contradicción y complicación innecesaria.**
La página 10 dice que "Appendix B uses the proposition as a sufficient condition for uniqueness". La página 20 dice "we do not verify that implication here". Además:
- La unicidad es inmediata por la concavidad de log p y log q.
- La frontera es estrictamente cóncava en todo el tramo de Pareto sin las condiciones (i) y (ii) de la Proposición 3.1: si M < 0, en ese tramo Pi' > 0, y M/Pi'^3 < 0.

**11. La página 1 dice que el principal no ve el esfuerzo, y luego lo deduce.**
La página 15 dice que W es pública y que "The principal can therefore work out a_t". El contrato del periodo ya pasó, pero en una relación repetida podría condicionar contratos futuros. Solo la restricción de Markov lo impide. Decirlo, o añadir a la página 1 "does not see when it matters for pay".

**12. El ancla en la literatura no está respaldada.**
- "Contract theory usually takes each party's share in that bargain as given": el cuerpo no lo sostiene.
- Con delta tendiendo a 0 y el piso activo, la agente puede conservar excedente. Es la renta clásica por responsabilidad limitada, que ya depende de la riqueza. El paper debe separar su resultado de esa renta. De memoria, a verificar: Pitchford (1998), Balkenborg (2001), Demougin y Helm (2006).
- Página 7: "nests the principal-as-designer benchmark as the limit delta to 0". Solo en el régimen holgado, porque el benchmark de 2.3 no tiene piso.

**13. Figura 1.**
No aparece el principal, ni los pesos, ni la parte del excedente (el resultado). "Wage floor -> Nash bargaining" la pone como paso temporal cuando es una restricción. El texto empieza por negociar y la figura por la riqueza. El lazo "pay net of effort cost" sale de "Output and pay", aunque el costo viene de "Unseen effort". Y el lazo no sirve al resultado (punto 3). Si se mantiene el resultado estático, sirve más la frontera de la Figura 3, o una figura de un periodo sin lazo.

**14. Otros del cuerpo.**
- Página 14: "improve welfare not only by relaxing the constraint directly". El mismo apartado muestra que el piso no restringe al planificador, así que el único canal es Delta(W).
- Página 14: "Nash equilibrium" por solución de Nash.
- Página 12: "a third layer ... on top of the two already identified" no casa con la descomposición en dos términos de la Proposición 3.3.

## 2. Respuestas de la página 1 (escritas tras leer solo la página 1)

(a) Pregunta: si la parte de las ganancias que efectivamente se lleva el agente depende de su riqueza, aun cuando los pesos de Nash son fijos. Es decir, hacer endógeno el "poder de negociación".

(b) Un periodo: la riqueza del agente fija un piso de pago (más bajo cuanto más rica); principal y agente negocian a la Nash, con pesos constantes, un contrato de un periodo (pago fijo más fracción del producto); ella elige un esfuerzo que él no ve; se realiza el producto y se le paga; su pago menos el costo del esfuerzo se suma a la riqueza, que fija el piso del periodo siguiente.

(c) Resultado: si el piso no muerde, su parte de las ganancias es igual a su peso; si muerde, una agente más pobre puede quedarse con más de lo que su peso le da.

(d) Por qué sería cierto: con el piso activo el pago fijo ya no sirve para transferir, solo queda la fracción del producto, que además cambia el esfuerzo y el tamaño del excedente. La frontera de utilidad deja de ser una recta y Nash ya no reparte en proporción a los pesos.

(e) Lo que no me cuadra: (1) "cannot be paid below a floor" con producto normal y contrato lineal es imposible si beta > 0; o el piso es sobre el pago fijo, o sobre el esperado, o no se cumple. (2) "can end up with more": no dice cuándo ni respecto de qué; "más fracción" no es "mejor". (3) Más riqueza da menos reparto: va contra la intuición usual y la página no dice que ese sea el signo ni a quién protege el piso. (4) No se dice por qué el piso baja con la riqueza. (5) El costo del esfuerzo sale de la riqueza, y el principal no ve el esfuerzo: entonces no ve la riqueza, pero el piso depende de ella. (6) El agente nunca consume. (7) "Take one period at a time" suena a instrucción y deja el lazo de la figura sin función: el resultado anunciado es estático. (8) La figura no tiene al principal, ni los pesos, ni el producto como algo distinto del pago, y no muestra el resultado; el texto empieza por negociar y la figura por la riqueza. (9) "gains from their relationship", "gains from agreement", "surplus": tres nombres, y no sé en qué unidades se mide la parte.

(f) Seguiría leyendo: sí, con reservas. La pregunta es buena y el mecanismo (utilidad no transferible por responsabilidad limitada) es creíble. Quiero ver el signo, bajo qué condiciones, y si la dinámica agrega algo o es decorado.

## 3. Promesa contra cuerpo

| Frase de la página 1 | Veredicto | Dónde | Comentario |
|---|---|---|---|
| "A risk-neutral principal (he) and a risk-averse agent (she) divide the gains ... by bargaining." | cumple | p. 2 y 3 | |
| "Contract theory usually takes each party's share ... as given." | a medias | sin apoyo; p. 7 solo da el caso del principal diseñador | Punto 12. |
| "the share the agent actually obtains depends on how wealthy she is." | a medias | p. 9 a 12 | Solo estático, con gamma_w > 0 y bajo el umbral. |
| "bargain over a one-period contract: a fixed payment and a share of output." | cumple | p. 2, 3 | |
| "The bargaining is Nash, with weights that never change." | cumple | p. 3 | |
| "The agent cannot be paid below a floor" | contradice | p. 3 | Se la puede pagar bajo el piso en la cola. |
| "the floor is lower the wealthier she is." | a medias | p. 2 | gamma_w >= 0 admite piso constante. |
| "she chooses an effort that the principal does not see" | a medias | p. 3, 15 | Lo deduce en la etapa 5. |
| "output is realized and she is paid." | cumple | p. 3 | |
| "Her pay, net of the cost of effort, adds to her wealth" | cumple | ec. (3), p. 15 | Con doble conteo (punto 6). |
| "that wealth sets next period's floor (Figure 1)." | cumple | p. 15 | No tiene consecuencias en ningún resultado. |
| "Take one period at a time." | a medias | secc. 2 y 3 contra secc. 4 | La negociación de un periodo aislado no es la del modelo recursivo. |
| "When the floor does not bind, the agent's share ... equals her bargaining weight." | a medias | p. 8, 9 cumple; Def. 4.1 lo rompe | Punto 3. |
| "the only way to move surplus between the two is the share of output" | cumple | p. 10 | El pago fijo se mueve con beta, cosa que conviene decir. |
| "which also changes how much surplus there is" | cumple | p. 10 | La frase del cuerpo sobre la dirección está mal (punto 2). |
| "a poorer agent can end up with more of those gains than her weight gives." | a medias | Prop. 3.2, p. 12 | Circular y solo nu >= kappa. Es cierto siempre (punto 1), en fracción, no en nivel. |

## 4. Escritura, páginas 1 a 3

| id | pág. | prioridad | texto citado | problema | propuesta |
|---|---|---|---|---|---|
| F1 | 1 | alta | "Take one period at a time." | Instrucción sin objeto; oculta que se ignora el futuro. | "Within a single period, with wealth given:" |
| F2 | 1 | alta | "a poorer agent can end up with more" | "can" sin condición; "poorer" no está ligado a "binds". | "When it binds, which happens when she is poor, she gets more of the gains than her weight, and more so the poorer she is." |
| N1 | 1, 3 | media | "gains from their relationship", "gains from agreement", "surplus", "gain over its outside option" | Cuatro nombres para un objeto, medido además en equivalentes ciertos sin decirlo. | Definir "surplus" una vez y usar solo ese. |
| F3 | 1 | media | "In this model the share the agent actually obtains depends on how wealthy she is." | No dice el signo. | "... is larger the poorer she is, once the wage floor binds." |
| S1 | 2 | media | "(the quadratic effort cost standard in CARA-normal moral hazard models)" | Comentario entre paréntesis que no hace falta. | Cortar. |
| F4 | 2 | alta | "Holmström and Milgrom (1987) show ... We therefore restrict" | El "therefore" no vale con responsabilidad limitada. | "We restrict attention to linear contracts." y explicar el alcance. |
| N2 | 2 | media | w_t, w barra inferior, w barra, W_t, W barra, Pi barra, CE barra | La barra superior marca un piso base, un umbral y opciones externas; w y W se confunden. | Renombrar el piso base (por ejemplo b). |
| N3 | 2 | baja | gamma y gamma_w; k y kappa (p. 10) | Letras casi iguales para cosas distintas. | Otra letra para la pendiente del piso y para gamma sigma^2. S también nombra el dominio de riqueza (p. 16). |
| S2 | 3 | alta | "it would shift with a*_t = beta_t theta/k" | Usa la solución del esfuerzo antes de derivarla (criterio de modelo, punto 4). | "it would move with effort, and hence with beta_t, and the constraint would no longer be linear." |
| S3 | 3 | media | párrafo "We treat y as an exogenous constant ..." | Defensa técnica en medio de la presentación; corta el camino a las etapas. | Dejar el supuesto y una frase económica; el resto a una nota o apéndice. |
| F5 | 3 | media | "It is negative in any calibration where expected output is not large relative to volatility." | Es un supuesto presentado como hecho. "Calibration" sin que haya ninguna. | "We assume y < 0." (con la barra inferior) |
| S4 | 3 | baja | Remark 1.1 | Responde a una objeción antes de que el lector tenga el resultado. | Reducir a una frase o mover después de la sección 2.2. |
| R1 | 3 | baja | "The contract of period t lasts one period. ... links one period to the next" | Repite lo dicho en la página 2 y en la etapa 5. | Dejar solo "Wealth is the only link between periods." |

Fuera del rango, pero contra la regla de no anunciar: página 7 "Section 3.1 shows", página 9 "Section 3.3 shows".

## 5. Veredicto

La pregunta y el mecanismo estático tienen sentido, y el resultado es más fuerte de lo que el borrador cree: con el piso activo la fracción de la agente supera su peso y baja con la riqueza sin la condición (2) y para todo nu y kappa. Antes de seguir con estilo hay que rehacer la Proposición 3.2, corregir la frase de la página 10 y el final del apéndice C, y decidir si el paper es estático o dinámico y si promete fracción o bienestar de la agente.
