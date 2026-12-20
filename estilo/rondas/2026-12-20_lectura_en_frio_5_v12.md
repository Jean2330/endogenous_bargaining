# Lectura en frío 5 y auditoría de la prueba, versión 12

Fecha: 2026-12-20. Lector sin la conversación, una pasada, sobre `borradores/2026-12-20_bargaining_v12_limpio.pdf` (5 pp.). Probó el teorema con un resolvedor por fuerza bruta independiente de las fórmulas del paper (400 sorteos con r de 0,05 a 8, más un barrido de monotonía en 60 pares de parámetros).

## Cotejo hecho después del informe

- Teorema 1: sin contraejemplos. La figura se reproduce (W=0,2: fracción 0,75, beta 0,400, CE 0,090). Con r>3 el acuerdo sí falla cerca de 1/4, así que la condición r<3 hace falta.
- Falsa alarma: el lector dice que el apéndice define c := 2w/(r-1). En el .tex es c := raíz de 2w/(r-1); la extracción de texto del PDF perdió la raíz. No hay que corregir.
- Confirmado, en el apéndice: (a) la frase "I lies strictly between 1/2 and beta^e" es falsa, porque el conjunto donde Pi>0 está centrado en 1/2; lo correcto es que el maximizador está del lado de 1/2 (por m>0) y por debajo de beta^e; (b) el caso w = (r-1)/8 con r>1 queda sin cubrir, porque CE(1/2)=0; (c) la razón para tomar beta>=0 es incorrecta: con beta<0 ella elige a=0 y el total es -r beta^2/2<0, no "mismo CE que -beta"; (d) la monotonía de Q en w necesita m>0, que sí se cumple en el punto usado; (e) la continuidad en w pide un argumento de máximo (Berge), no solo unicidad; (f) falta la prueba de r=1; (g) la oración sobre la fracción que tiende a uno debe decir r<3.
- Confirmado, en el texto: "Holmström y Milgrom" obtienen linealidad en un modelo dinámico; el piso es solo sobre el salario fijo, y con producto normal no hay responsabilidad limitada; la sección 4 ignora la región sin acuerdo, que es absorbente; "A larger share is not a larger gain" es una oración "no es X"; la etapa 5 y la palabra "period" anticipan la sección 4.

## Informe del lector (resumen fiel)

1. Lectura: tras la sección 2 se sabe qué es el modelo y cuál es la pregunta. Dudas: de dónde sale w(W) (reducida, puede ser negativa pese a "minimum salary"); la barra de W existe solo si w* está en el rango de w; la oración "a poorer agent comes with more money that is hers in any agreement" es difícil; θ y k se usan una vez; el nombre de 1/(1+r) cambia entre texto y apéndice; el párrafo de literatura interrumpe después de la figura.
2. Matemática: lista (a) a (g) de arriba. Resisten: el piso ata cuando w>w*, concavidad de G en x, condición de primer orden e identidad (1), m(β^e)=1 y m(1/2)=0, los dos casos de G'(x^e), monotonía para r<1 y r>1, necesidad de w<1/4, la desigualdad (r-1)/8 <= 2(r-1)/(r+1)^2 si y solo si r<=3, el corolario.
3. Mundo: el piso solo cubre α; con producto normal la paga α+βy no tiene cota, así que la riqueza no limita lo que se le puede hacer pagar y la comparación con Pitchford pide cuidado; la sección 4 omite la absorción sin acuerdo, la miopía y que la deriva positiva da W que tiende a infinito condicionado a seguir en acuerdo; la renegociación es un supuesto; "el mínimo baja con la riqueza" es un supuesto sobre w; el título sugiere bienestar y la nota sobre CE debería estar en la sección 1.
4. Escritura: sin guiones largos; una oración "no es X" (arriba); salto sin explicar entre "ella tiene más de delta" y "el objetivo crece hacia 1/2" (falta decir que lo da (1) con m=1); "positive mean after any agreement" necesita "porque CE>0".

Guiones del lector: `coldread5/work/bf.py`, `bf2.py` en el scratchpad de la sesión.
