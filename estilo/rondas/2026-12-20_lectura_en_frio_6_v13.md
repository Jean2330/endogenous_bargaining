# Lectura en frío 6 y auditoría de la prueba, versión 13

Fecha: 2026-12-20. Segundo lector sin la conversación, una pasada, sobre `borradores/2026-12-20_bargaining_v13_limpio.pdf` (6 pp.). Resolvedor de fuerza bruta propio (rejilla de 801 beta por 1201 alfa más Nelder-Mead, 900 sorteos con r de 0,05 a 8, w hasta w* menos 2).

## Cotejo hecho después del informe

- Teorema 1 y Corolario: sin contraejemplos otra vez. Por debajo de w*: beta = 1/(1+r), lambda = delta. Por encima: alfa = w, beta estrictamente entre 1/2 y 1/(1+r), lambda > delta, identidad (1). Sin acuerdo solo con r > 3.
- Confirmado, en la prueba: (a) en el texto principal, "delta/CE falls below (1-delta)m/Pi" supone Pi(1/(1+r)) > 0; si no, 1/(1+r) cae fuera del intervalo donde Pi > 0 (ejemplo r = 0,5, delta = 0,5, w = 0,23). El apéndice lo trata bien, el texto principal no lo dice; (b) el apéndice dice "Throughout r distinto de 1" y luego prueba el caso r = 1; el argumento de que el mínimo ata no usa r distinto de 1; (c) la continuidad por el teorema del máximo pide un conjunto factible compacto: hay que extender N por cero a {alfa >= w, CE >= 0, Pi >= 0}; (d) en la existencia con r <= 1 y w <= 0 falta citar que CE(beta^e) > 0 sale de CE > delta S > 0.
- Confirmado, precisiones: el máximo de CE en el ejemplo está en W cerca de 0,213 y no en 0,2; la figura dibuja hasta W = 0, donde no hay acuerdo; la existencia vale también en r = 3 (cota exacta 2(r-1)/(r+1)^2, igual a 1/4 en r = 3; para r > 3 el acuerdo falla justo en esa cota).
- Confirmado, en el texto: "one shows that then the minimum binds" es una promesa sin razón; el párrafo después del teorema mezcla r = 1 con r < 3; dos nombres para 1/(1+r) (texto y apéndice) y w es función y número; "the minimum is lower the richer she is" repite un supuesto como si fuera hallazgo; "study it" en la literatura no tiene referente; la fecha sale dos veces en la portada; la parte 2 del teorema es en buena parte la definición de lambda con alfa = w.
- No requiere cambio: la cita de Holmström y Milgrom ya dice modelo dinámico; las otras observaciones sobre mundo y escritura salieron limpias (sin oraciones "no es X", sin guiones largos, la acción de la fracción contra el bienestar se explica bien).

## Informe del lector (resumen fiel)

1. Lectura: tras la sección 2 se sabe qué es el modelo y cuál es la pregunta. Fricciones: promesa en la prueba principal; dos nombres para la misma cantidad; θ y k aparecen una vez; los símbolos del apéndice se justifican localmente; etapa 1 repite la sección 2; el título está en minúsculas.
2. Matemática: (a) a (d) de arriba, más la precisión de existencia y el ejemplo. Resisten: el mínimo ata para w > w*, concavidad de G, derivada y signo de m, identidad (1), el reparto de casos en Pi(beta^e), la monotonía por Q con ambos signos, el límite lambda a 1, el corolario, la algebra de la sección 4.
3. Mundo: el piso y Pitchford; ninguna oración sugiere que más fracción sea mejor.
4. Escritura: sin oraciones "no es X", sin guiones largos en el texto.

Guiones del lector en el scratchpad de la sesión (`coldread6/work/`).
