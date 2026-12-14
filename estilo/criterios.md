# Criterios de escritura

Versión corta del estándar para `bargainigpower_draft.tex`. El procedimiento completo, las reglas con su fuente y los patrones de texto sin editar están en el skill `.claude/skills/auditoria-escritura/SKILL.md`. Las frases que se vayan marcando se guardan en `estilo/registro_de_ejemplos.md`.

Importado el 2026-12-09 del proyecto de papers (`projects/papers/estilo/` y el skill `academic-prose-discipline` del repo de Mauricio) y adaptado a este paper: un solo autor en la redacción, teoría de contratos, y un lector que no vio las versiones anteriores.

## Estándar

Cochrane: cada frase dice algo y quiere decir lo que dice; nada antes del resultado principal que el lector no necesite para entenderlo; lo dicho una vez no se repite; los previews y los recalls delatan mal orden; las notas al pie no son para comentarios entre paréntesis.

Libros de apoyo, en `~/Documents/personal/writing`:

- Thomson, *A Guide for the Young Economist*: un nombre por concepto, notación reconocible, nada que se use una o dos veces recibe nombre, frases cortas, consistencia.
- McCloskey, *Economical Writing*: evitar la variación elegante, ser concreto.
- Strunk y White: omitir palabras innecesarias.
- Pinker, *The Sense of Style*: la maldición del conocimiento.

## Reglas del proyecto (siempre, en el paper y en todo lo que se escriba)

- Sin guiones largos ni medios en la prosa. Los guiones simples en compuestos (principal-agent, Holmstrom-Milgrom) se quedan.
- Sin la construcción "no es X sino Y". Se enuncia directamente lo que sí es.
- El cuerpo del paper no menciona código, nombres de archivos ni de funciones. Esas notas van a `NOTES.md`.
- El paper no cita `NOTES.md` ni ningún markdown interno.
- Se escribe `\implies` y no `\Longrightarrow`.
- Los umbrales y puntos críticos siguen la notación de la literatura de contratos (barra, sombrero, tilde, subíndices de rol), sin abreviaturas con `\mathrm{}` como hi o lo.
- `thesis_draft.tex` no se edita. Todo arreglo va en `bargainigpower_draft.tex`.
- Los bloques de color (olive, azul, rojo) llevan "\\" para separar párrafos y no líneas en blanco.
- Cada párrafo usa solo lo que se dijo antes y no trabaja sobre lo que viene después. El lector no sabe qué sigue, y hay que convencerlo de seguir leyendo. Sin promesas a futuro ("W_t se introduce en la Sección 2.2", "la Sección 4 muestra que", "como veremos"). Si un párrafo necesita un objeto, el objeto se define antes. (Jean; Cochrane sobre previews y recalls; Thomson 3.7)

## Orden de un paper de este tipo

1. **Primero lo que el lector necesita para creer el resultado principal.** Juego, timing y qué se negocia, la restricción de responsabilidad limitada y su efecto sobre β y λ, y el ejemplo numérico. Las condiciones técnicas y las pruebas van después o al apéndice.
2. **Intuición antes del formalismo.** Cada condición se presenta con su sentido económico y luego con su nombre formal. Se vuelve a la intuición cada dos o tres páginas dentro de una derivación larga.
3. **Cada sección se entiende sola.** Si depende de la introducción para entenderse, o la repite, es un hallazgo de estructura.
4. **Pocos resultados, bien presentados.** Con cinco proposiciones, se pregunta cuáles se pueden fundir, bajar a corolario o mandar al apéndice.
5. **Todo argumento informal apunta a un resultado, una definición o una prueba que existe.**

## Cómo se presenta un modelo (de los actores a las reglas)

Destilado de Thomson 3.7 y 4.2, Cochrane, y de cómo abren el modelo Holmström-Milgrom (1987), Spear-Srivastava (1987), Thomas-Worrall (1990) y Battaglini (2005). Ninguno de los cuatro divide su sección del modelo en subsecciones: la abren con una frase concreta (quiénes son y qué hacen) y definen cada símbolo al primer uso.

1. **Primero un párrafo en lenguaje llano.** Sin símbolos ni términos técnicos: quiénes son, qué hacen en un periodo y qué observa cada uno. El lector sabe de qué trata el modelo desde la primera frase. (Spear-Srivastava abren con una frase de qué es el juego y el timing en dos oraciones.)
   Orden del paper (Jean, 2026-12-14, referencia Rubinstein): la pregunta y la respuesta en dos párrafos, la identidad de negociación sobre una frontera cualquiera, de dónde sale la frontera, un teorema, y después lo demás. Sin anunciar secciones ni resultados numerados.
2. **Cada actor por separado, antes de reunirlos.** Tecnología, preferencias y contrato primero. La economía propiamente dicha (restricciones, negociación, equilibrio) después. (Thomson 4.2)
3. **El timing al final de la presentación**, cuando cada paso ya tiene nombre. Es una lista numerada de etapas. Las etapas se llaman "etapa 1, 2, ..." y no "t=0", para no chocar con el índice de periodo.
4. **Cada término se define solo con términos ya definidos.** Una variable de estado se define antes del primer párrafo que la usa. No se introduce notación dentro del enunciado de una proposición. (Thomson 3.7)
5. **El timing dice qué enlaza un periodo con el siguiente.** Si solo la riqueza lo hace, se escribe así.
6. **Sin promesas.** Cero frases "se discute en la Sección X" dentro del modelo. Si algo se justifica después de usarse, se reordena.
7. **Una sola notación, la menor posible.** Los resultados se escriben con los objetos del modelo (contrato, bono, salario, CE, Π). No se introduce un símbolo para luego esconderlo en otro, y antes de crear uno se busca una normalización o una palabra. (Jean, 2026-12-14)

## Formato de una ronda

Cada ronda abre con el borrador (archivo y fecha), el alcance y el criterio, y luego cuatro tablas:

1. **Estructura (S):** qué de la sección no hace falta antes del resultado, qué depende de otra parte.
2. **Frases que no dicen lo que parecen (F):** dónde, texto, problema, propuesta.
3. **Repeticiones (R):** lo dicho dos veces dentro del alcance.
4. **Nombres y notación (N):** una letra con dos usos, dos letras casi iguales, varias palabras para lo mismo.

Cada hallazgo cita página y texto. Las propuestas son reescrituras concretas, no consejos. Las rondas se guardan en `estilo/rondas/` y se anotan en `estilo/rondas/INDICE.md`.

## Versiones de trabajo y cajas de decisión

Las reescrituras viven en `borradores/` como `AAAA-MM-DD_nombre_vN.tex`, con dos PDF: el marcado (cajas de decisión, texto que sale en rojo tachado y texto nuevo en verde) y el limpio. Las macros están en `decisiones.sty` (`\decisionbox`, `\quitado`, `\puesto`, `\verde`) y se cargan con `\usepackage{decisiones}`. La versión limpia se compila con `latexmk -pdf -usepretex='\def\limpio{}' archivo.tex`.

Cada caja dice qué se hizo y qué alternativas había, para que Jean o una asesora contesten sin releer todo. Las cajas son internas: el paper nunca las cita. `bargainigpower_draft.tex` sigue siendo el borrador vigente hasta que una versión de `borradores/` se promueva a él.

## Reglas de alcance

- Una sola pasada de estilo no cuenta como verificación. Si importa, una segunda lectura por separado, hecha por un lector que no vio la primera.
- Una auditoría de estilo no reabre la matemática. Si al reescribir una frase cambia lo que afirma, se separa y se marca como tema de matemática.
- Lo que depende de una decisión de Jean (por ejemplo mover un resultado al apéndice) se marca como pregunta, no como corrección.
