---
name: auditoria-escritura
description: Audita la escritura de un borrador de teoría económica (paper, sección, párrafo o frase) con el estándar de Cochrane y devuelve hallazgos en tablas con propuestas concretas de reescritura. Úsalo cuando Jean pida "audita el estilo", "revisa la redacción de esta sección", "busca frases que no dicen lo que parecen", "busca señales de IA", "revisa si esto se repite", "qué se puede cortar", o cuando Jean redacte una sección y quiera que la auditemos. No verifica matemática ni reabre demostraciones salvo que algo de estilo las toque.
---

# Auditoría de escritura

Este skill dice cómo hacer una ronda de estilo sobre `bargainigpower_draft.tex` o sobre una versión de trabajo en `borradores/`. El estándar corto vive en `estilo/criterios.md`. Aquí están el procedimiento, las reglas con su fuente y los patrones que hay que buscar.

Importado el 2026-12-09 del skill del mismo nombre del proyecto de papers, que a su vez condensa `academic-prose-discipline` del repo de Mauricio. Donde difieren, manda este archivo.

## Reglas del proyecto que este skill respeta

- Toda ronda dice a qué versión del borrador se refiere (archivo y fecha) y se anota en `estilo/rondas/INDICE.md`.
- `thesis_draft.tex` está congelado. Los arreglos van en `bargainigpower_draft.tex` o en una versión de `borradores/`.
- Una auditoría de estilo no reabre la matemática.
- Todo lo que se escribe, en los archivos también, va sin guiones largos ni medios y sin la construcción que niega algo para afirmar otra cosa.
- El cuerpo del paper no menciona código, archivos ni funciones, y no cita `NOTES.md`. Esas notas van a `NOTES.md`.
- Se escribe `\implies`. Los umbrales siguen la notación de la literatura de contratos (barra, sombrero, tilde, subíndices de rol).
- En los bloques de color (olive, azul, rojo) los párrafos se separan con "\\" y no con líneas en blanco.
- Nada de commit ni push de una ronda sin que Jean la haya visto, salvo que haya pedido lo contrario.

## 1. Antes de empezar

Fija tres cosas y escríbelas al abrir la ronda. Si falta una, pregunta.

1. **Versión del borrador.** Nombre de archivo y fecha. Si es el borrador principal, el commit.
2. **Alcance.** Secciones y páginas. Las páginas que cito son las del PDF compilado.
3. **Criterio.** Estándar de Cochrane, más lo que Jean pida (solo señales de IA, solo comprensión, solo notación).

Lee todo el alcance antes de marcar nada. Un hallazgo de repetición o de estructura exige haber visto el resto de la sección.

## 2. El estándar

Cada regla lleva su fuente para poder citarla al marcar. La fuente es procedencia y no un envío a otro documento.

### Estructura

- **El resultado principal primero.** Nada aparece antes del resultado principal que el lector no necesite para entenderlo. Los calentamientos, las réplicas y las generalizaciones van después o al apéndice. (Cochrane)
- **Cada sección se entiende sola.** Si depende de la introducción para entenderse, o la describe dos veces, es un hallazgo de estructura. (Cochrane, Thomson)
- **Pocos resultados, bien presentados.** Con varias proposiciones, pregunta cuáles se pueden fundir, bajar a corolario o mover al apéndice. Es pregunta para Jean, no corrección. (Thomson)
- **Intuición primero, formalismo después.** Cada condición técnica se presenta con su sentido económico y luego con su nombre formal. Vale para el resumen, la introducción, los enunciados y las aperturas de sección, y cada dos o tres páginas dentro de una demostración larga. (Golub)
- **Alcance honesto.** Si una lista dice "existencia exige X, unicidad exige Y", cada elemento tiene que ser una condición real sobre los primitivos y no la repetición de lo que significa la propiedad. Si la condición aún no se puede explicar, se dice que se desarrolla más adelante. (Golub)
- **Cada argumento informal tiene un hogar formal.** Una intuición que alude a un argumento debe apuntar a un resultado, una definición o una demostración que existe. Lo que se enuncia y se demuestra va en un entorno (lema, proposición, observación). (Golub)

### Párrafo

- **Una idea por párrafo y una primera frase que diga para qué sirve.** Diagnóstico barato: leer solo la primera frase de cada párrafo, en orden. Si esa secuencia es el argumento de la sección, funcionan. Se hace sobre una sección terminada, no mientras se redacta. Cuatro excepciones legítimas: el párrafo de continuación, el de construcción (la tesis no se entiende antes de la preparación), el ejemplo y el que ya tiene un encabezado que nombra el tema. (McCloskey, Pinker)
- **Cohesión por repetición de palabras clave y no por conectores.** "Furthermore", "moreover" y "therefore" en casi cada frase delatan un párrafo sobreseñalado. (McCloskey)
- **Lo conocido al principio de la frase, lo nuevo al final.** (McCloskey, Pinker)
- **Promesas a futuro y párrafos que miran adelante.** Cada párrafo debe usar solo lo dicho antes. Se marca toda frase del tipo "se introduce en la Sección X", "la Sección Y muestra que", "como veremos", y todo párrafo que use un objeto no definido todavía. La corrección es definir el objeto antes o mover el párrafo. Búsqueda: `Section~\\ref`, `Remark~\\ref`, "as we will", "later", "below". (Jean; Cochrane; Thomson 3.7)
- **Previews y recalls.** Un "recall from Section 2" o un "as we will see" indica mal orden: la solución es reordenar. Si la repetición sirve de verdad (concepto central, lector que llega a media lectura), se marca como tal y se deja. (Cochrane)
- **Lo dicho una vez no se repite.** En la segunda y tercera presentación de un mecanismo, se señala solo lo que cambia. (Cochrane)

### Frase

- **Verbos activos.** Buscar "is", "are", "there is" y, para cada uno, el verbo que se esconde en un sustantivo. (McCloskey, Pinker)
- **Apuntar al mundo y no a la actividad del investigador.** "X reduce Y" en lugar de "examinamos la relación entre X e Y". (Pinker)
- **Frases cortas.** Una frase de unas 65 palabras con cuatro cláusulas se parte. Una definición de más de dos frases o una proposición de más de cuatro líneas pide notación más ajustada. (Thomson)
- **No empezar una frase con un símbolo.** El texto debe leerse coherente si se quitan todos los símbolos. La primera vez que aparece un símbolo en un párrafo, se nombra; la primera vez que aparece el nombre de un objeto, se le pone su notación. (Jackson)
- **Repetir el sustantivo donde haya ambigüedad.** Entre un pronombre y repetir la palabra, repetir. (Mauricio, 2026-08-17)
- **Cada frase dice algo y quiere decir lo que dice.** Para toda frase que contrasta, pregunta si la alternativa era plausible para algún lector. Si no, la cláusula de contraste sobra.

### Nombres y notación

- **Un nombre por concepto.** Tres palabras para el mismo objeto es variación elegante, y casi siempre apunta a un objeto sin nombre definido. (McCloskey 20, Thomson 3.11)
- **Una letra, un uso.** Letras casi iguales (v y ν) o una letra con dos usos son hallazgos. Ejemplos de este paper: μ y ν ya chocaron una vez, y el subíndice t de β sugiere variación en el tiempo donde la parte estática no la tiene. (Thomson 2.2)
- **Nada que se use una o dos veces recibe nombre ni notación.** (Thomson 2.5)
- **Términos definidos que chocan con el uso corriente** se renombran o se marcan como formales.
- **Notación auxiliar definida en el lugar de uso.**
- **Etiquetas con números o romanos** ("Condition (C3)", "Case II") obligan a volver atrás. Mejor abreviaturas que se recuerden. (Golub)

### Palabras

Tachar o reescribir: `utilize`, `very`, `hopefully`, `respectively`, `vis-à-vis`, `in terms of`, `due to`, `the above`, `the former/the latter`, `it should be noted that`, `clearly`, `obviously`, `of course`, `interestingly`, `novel` y `striking` sobre el propio trabajo, `we attempt to`, `iff` en prosa (escribir "if and only if"), `e.g.`/`i.e.`/`etc.` en prosa formal. "Future research should examine X" se borra entero. (McCloskey, Cochrane, Nikolov)

### Figuras y tablas

Impresas en blanco y negro: la información va en líneas continuas o discontinuas y en etiquetas, y los pies no dicen "la curva roja" sin decir también "la continua". Los pies dicen qué muestra la figura y cómo se lee, y el resultado va en el cuerpo. Un lector debe poder entender el paper sin mirar la figura. (Golub)

## 3. Patrones que delatan texto sin editar

Son hipótesis de patrón y no leyes. Cuando un ejemplo no encaje, abre un patrón nuevo en lugar de forzarlo. Los ejemplos van a `estilo/registro_de_ejemplos.md`.

- **Negación contrastiva (NC).** Una frase que niega algo que ningún lector suponía para introducir lo que sí dice. Se reescribe como afirmación directa.
- **Pseudopedagogía (PP).** Tiene la sintaxis de una explicación y ningún contenido. Prueba: ¿habría sido posible que la alternativa fuera cierta? Si no, se borra la cláusula.
- **Tono de ayudante servicial (AS).** Parafrasea la frase anterior o explica una inferencia que el lector ya hizo. Peor en la segunda y tercera presentación de un mecanismo.
- **Palabras inventadas (PI).** Un sustantivo que parece término técnico y no lo es. Se busca; si no existe, se usa el que usan los economistas.
- **Condición con nombre vago (CV)** en el resumen o la introducción. Primero se describe el contenido económico.
- **Torre de sustantivos (TS).** "Signal payoff relevance". Se reescribe con verbos y posesivos.
- **C1, conteo anunciado y luego la instancia.** "Hay dos márgenes, y este es uno de ellos: ..." Se enuncia el punto y el marco solo si los demás miembros se desarrollan.
- **C2, conteo anunciado y luego el ranking.** "Hace dos cosas, y solo la segunda importa." Se dice cuál importa y por qué.
- **C3, compresión por transiciones evitadas.** Dos ideas unidas por punto y coma o por una aposición cuando tocaba una transición o una segunda frase.
- **C4, sustantivo sin dueño.** "Cada condición", "el paso", "el argumento", sin decir de qué.
- **C5, puntero que manda a buscar.** "En su última frase", "como describe el pie". Se dice qué dice esa frase.
- **C6, conteo que se descuadró.** "Tres casos" tras una edición que dejó dos o cuatro. Se recuenta contra la lista o se borra el número.
- **C7, máxima.** Frase balanceada como eslogan, con un par antitético o una coda corta que suena concluyente y dice poco. Se dice el hecho una vez, en declarativa.
- **C8, modismo desajustado.** Una expresión hecha cuyo sentido idiomático no es el que se quería. Se dice lo literal.
- **C9, composición por acreción.** La frase se construyó de izquierda a derecha y la cláusula que debía enmarcarla llega al final como coda. Se decide para qué es la frase antes de escribirla, o se le da su propia frase.
- **Jerga prestada.** Palabras de otra literatura usadas sin definir. Se dice en los términos del modelo.
- **Historia de revisión en el cuerpo (HR).** "Esta versión agrega...", "como se discutió antes". El lector no vio las versiones.

## 4. Procedimiento

Varias pasadas baratas, cada una con un solo foco. Después de cada una la pregunta es: ¿puedo decir lo mismo en menos espacio?, ¿tengo que decir esto?

1. **Estructura.** Orden de la sección, qué va antes del resultado principal, dependencias entre secciones.
2. **Párrafos.** Primera frase de cada párrafo en orden, una idea por párrafo, cohesión, repeticiones.
3. **Frases.** Las que no dicen lo que parecen. Para cada una: texto, problema, reescritura.
4. **Nombres y notación.** Concordancia de términos y letras en todo el alcance.
5. **Señales de IA.** Los patrones de la sección 3 y las búsquedas automáticas de la sección 6.
6. **Figuras y tablas.**

No marques todo. Una primera pasada con 200 hallazgos produce a un redactor a la defensiva, y con 30 bien escogidos produce una revisión. Ordena por prioridad (alta, media, baja) y deja la cola larga para una segunda ronda.

## 5. Formato de salida

Archivo `estilo/rondas/<AAAA-MM-DD>_ronda_<tipo>_<n>.md`. Abre con el borrador (archivo y fecha), el alcance, el criterio, la fecha y la nota de que fue una sola pasada de un solo lector. Después, cuatro tablas:

1. **Estructura (S):** qué de la sección no hace falta antes del resultado, qué depende de otra parte.
2. **Frases que no dicen lo que parecen (F):** dónde, texto, problema, propuesta.
3. **Repeticiones (R):** lo dicho dos veces dentro del alcance.
4. **Nombres y notación (N):** una letra con dos usos, letras casi iguales, varias palabras para lo mismo.

Si la ronda busca señales de IA, agrega una tabla **C** con el patrón supuesto. Cada hallazgo cita página y texto textual, y la propuesta es una reescritura concreta, escrita en el idioma del paper. Ubica por página y por las primeras palabras del párrafo, nunca solo por número de línea del `.tex`.

Los hallazgos con id (`S1`, `F3`, `R2`, `N4`, `C5`) se pueden referenciar desde las cajas de decisión (ver `decisiones.sty`). Cada ronda se anota en `estilo/rondas/INDICE.md`.

Lo que depende de una decisión de Jean se marca como pregunta con tres partes: qué dice el texto ahora, qué diría en su lugar y por qué.

Cierra con próximos pasos, una recomendación, y lo que queda pendiente.

## 6. Búsquedas automáticas

Sobre cada `.tex` del alcance. Un acierto es un candidato y no un hallazgo: léelo antes de marcarlo.

- C1: `, and [^.]{0,60} (is|are) (one|an instance|a case) of (them|these|those)` y `in two ways|on two margins`
- C2: `, and only the (first|second|latter|former)`
- C3: `draws its|carries its|does (the|distinct) work` y las aposiciones con tres guiones seguidos (`-{3}`) sin "this is"
- C4: frase que empieza con `(Each|Both|The) (condition|step|part|case|argument|direction|sentence)s? ` sin un `of ` ni un `\ref` en las seis palabras siguientes
- C5: `(closing|opening|last|first|final) sentence|the caption's|as (above|below) described`
- C6: `\b(two|three|four|five|six) (settings|things|families|cases|steps|parts|ways)\b` (recuenta cada uno contra su lista)
- Palabras: `\b(utilize|very|hopefully|respectively|vis-à-vis|in terms of|due to|clearly|obviously|of course|interestingly)\b`
- Guiones largos y medios en la prosa: los caracteres Unicode correspondientes y `---` y `--` fuera de rangos numéricos
- Negación contrastiva: `\b(not|never|rather than)\b[^.]{0,80}\b(but|rather|instead)\b`
- Frase que empieza con símbolo: un `$` como primer carácter tras un punto o un salto de párrafo (`^\$`). Descarta las filas de tablas y matrices, que contienen `&`
- `\Longrightarrow` (debe ser `\implies`), y menciones a código, `NOTES.md` o `.py` en el cuerpo del paper
- Pronombres ambiguos: `\b(It|This|They|That) (is|are|has|have|shows|gives)\b` al inicio de párrafo

Solo las encuentra lo que se puede buscar. Lo demás (C7, C9, pseudopedagogía) lo encuentra un lector.

## 7. Reglas de alcance y honestidad

- **Una pasada no verifica.** Si importa, hace falta una segunda lectura por separado, hecha por un lector que no la haya hecho antes. Un subagente sin la conversación sirve como lector en frío.
- **Un lector fresco encuentra lo que el autor no ve.** Un cambio que solo cambia una palabra no lo necesita. Un recorte sí: lo que queda pegado a una eliminación es texto nuevo, y los defectos están en las uniones y no en lo que se quitó.
- **El autor manda sobre su prosa.** Una repetición que Jean quitó sigue quitada. Antes de proponer reponer algo, comprueba que no se haya cortado a propósito.
- **Los hallazgos de estilo no cambian afirmaciones.** Si al reescribir una frase cambia lo que afirma, se separa y se marca como posible tema de matemática.
- **No inventes la regla.** Cita la fuente de cada hallazgo. Si dos fuentes chocan, elige con criterio y di cuál elegiste.

## 8. Fuentes

McCloskey, *Economical Writing*; Cochrane, *Writing Tips for Ph.D. Students*; Thomson, *A Guide for the Young Economist*; Pinker, *The Sense of Style*; Strunk y White; Nikolov, *Writing Tips for Economics Research Papers*; Jackson, *How to present a theory paper*; y los criterios de teoría de Golub, tal como los recoge el repo de Mauricio (`~/repos/completely-mixed-equilibria/.claude/skills/academic-prose-discipline/` y `Theory-Paper-Style-Guide.md`, versiones largas de este material).
