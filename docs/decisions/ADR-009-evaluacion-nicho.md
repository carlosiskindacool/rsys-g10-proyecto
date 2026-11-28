# ADR-009 — Cómo evaluar si la cola larga recomendada es relevante

> Actualización 2026-11-23: esta es una propuesta histórica. La selección final se documenta en
> [ADR-010](ADR-010-reenfoque-cierre.md): calidad por regiones, sin nDCG ponderado/IPS,
> y desajuste de mediana respecto al historial. No aplicar las opciones de este ADR como protocolo vigente.

- **Estado:** propuesta. La decide el equipo antes de F8.
- **Fecha:** 2026-11-05
- **Propuso:** Elias Ayaach (track A), a partir de los resultados de F6.3.
- **Tareas:** la suite de métricas (F4) y su uso en F8–F10. Si se adopta, se agrega como tarea de F4.
- **Código:** `src/eval/niche.py`, `src/report/niche_eval.py`. La configuración está en
  `evaluation.niche` de `config/data.yaml`.
- **Cifras:** [`reports/niche_eval.md`](../../reports/niche_eval.md). Referencias en
  [`docs/literature/evaluacion_sesgo_popularidad.md`](../literature/evaluacion_sesgo_popularidad.md).

## Contexto

El protocolo (ADR-007) mide la calidad con nDCG@10 y Recall@10 contra los descubrimientos que el usuario hizo
después del corte. Esas escuchas no son una muestra neutra de sus gustos: los ítems populares se muestran más,
así que también se escuchan más. El feedback es *missing-not-at-random* (Steck 2011; Bellogín, Castells y
Cantador 2017; Yang et al. 2018). Un modelo anti-sesgo puede bajar el nDCG aunque sus recomendaciones de nicho
le gusten al usuario.

Pasa lo mismo en nuestros datos. En test, head es el 9 % del catálogo y el 32 % de los descubrimientos; tail es
el 72 % del catálogo y solo el 41 % de los descubrimientos. SASRec dedica el 51 % de sus listas a head y el 22 %
a tail.

Hay que evitar también el error contrario: una baja de nDCG puede ser una pérdida real. Random reparte las listas
como el catálogo (72 % tail) y casi no acierta. APLT, Coverage y Gini (F4.1–F4.2) miden exposición, no si lo
expuesto es relevante. Lo que hay que distinguir es la cola larga "plausible" de la cola larga "al azar".

Hoy no podemos medir si un ítem de nicho que el usuario nunca escuchó le habría gustado: no hay estudio con
usuarios ni evaluación online. Las dos opciones de abajo usan solo datos que ya tenemos.

## Opciones

### Opción 1: acierto por grupo de popularidad

Para cada grupo de ítem (head / middle / tail, calculado solo con train) se calcula qué fracción de los
descubrimientos del grupo puso el modelo en su top-10, sumando todos los usuarios.

Corte test, 115.779 usuarios:

| Modelo | % del top-10 head | % del top-10 tail | acierta head | acierta middle | acierta tail |
|---|---|---|---|---|---|
| Random | 8,9 % | 72,1 % | 0,02 % | 0,02 % | 0,02 % |
| MostPopular | 100 % | 0 % | 1,33 % | 0 % | 0 % |
| ItemKNN | 63,8 % | 9,9 % | 2,70 % | 1,36 % | 0,34 % |
| SASRec | 50,7 % | 21,9 % | 4,60 % | 3,60 % | 1,74 % |
| SQN (F6.3) | 51,6 % | 21,3 % | 4,66 % | 3,62 % | 1,76 % |

- **A favor.** Responde directo la pregunta: ¿acierta el modelo los descubrimientos de nicho que el usuario de
  verdad hizo? Esa es la única evidencia observada de que esos ítems le gustan. Si un modelo anti-sesgo sube su
  `% del top-10 tail` y también su `acierta tail`, esa cola larga no es al azar. Es fácil de explicar, no tiene
  hiperparámetros y reutiliza `item_group`.
- **En contra.** No ve los ítems de nicho que le habrían gustado al usuario y nunca encontró. No da una sola cifra:
  son tres columnas por modelo.
- **Lo que ya muestra.** Hay mucho espacio en tail: 4 de cada 10 descubrimientos son tail y los modelos aciertan
  el 1,7 %, frente al 4,6 % en head. El nDCG global casi no lo refleja, porque lo dominan los aciertos head. SQN
  acierta un poco más de tail que SASRec aunque su top-10 es algo más popular (una semilla, sin IC).

### Opción 2: nDCG@10 con pesos por propensión (IPS)

Cada acierto pesa w_i = P(i)^(−β), con P(i) la popularidad en train. Es la idea de *inverse propensity scoring*
de Yang et al. (2018): corrige que lo popular tenga más oportunidades de ser escuchado. β = 0 es el nDCG@10 actual.
La implementación es una versión autonormalizada por usuario, no el estimador exacto del paper.

Un acierto tail típico (popularidad mediana 607) pesa 4,7× uno head típico (13.242) con β = 0,5, y 21,8× con
β = 1. En el corte test:

| Modelo | β = 0 (nDCG@10 actual) | β = 0,5 | β = 1 |
|---|---|---|---|
| MostPopular | 0,0206 | 0,0027 | 0,0008 |
| ItemKNN | 0,0795 | 0,0420 | 0,0310 |
| ItemKNN (k=50) | 0,0775 | 0,0429 | 0,0322 |
| SASRec | 0,1946 | 0,1095 | 0,0806 |
| SQN (F6.3) | 0,1961 | 0,1102 | 0,0809 |

- **A favor.** Da una sola cifra corregida, comparable entre modelos. Ya cambia una comparación: con β = 0
  ItemKNN supera a ItemKNN (k=50), y con β ≥ 0,5 se invierten, porque k=50 acierta más cola larga. MostPopular
  cae 25 veces con β = 1.
- **En contra.**
  - El resultado depende de β, y β no tiene un valor "correcto". Hay que fijarlo antes de ver F8 y reportar
    varios.
  - Los aciertos en ítems muy raros pesan mucho y agregan varianza, así que hacen falta IC y quizás un tope
    al peso.
  - Supone que la popularidad sola explica por qué un ítem se escuchó.
  - Es menos intuitivo para el lector del informe.

### Opción 3 (complementaria): plausibilidad por contenido

Medir la similitud de géneros (`id_genres_tf-idf.tsv` de Music4All-Onion, ya descargado) entre los ítems de nicho
recomendados y el perfil del usuario en train. No es relevancia observada, pero separa la cola larga coherente
con sus gustos de la cola larga al azar, incluso para ítems que el usuario nunca escuchó. No está implementada.

## Propuesta para discutir

- **Opción 1 como métrica principal de "cola larga relevante" en F8–F10**, junto al nDCG@10 del protocolo. Es la
  más directa y la más fácil de defender en el informe.
- **Opción 2 como análisis de sensibilidad**, con β ∈ {0; 0,5; 1} fijado desde ya en `config/data.yaml`.
- **Fijar, antes de F8, cuánto nDCG@10 se acepta perder.** Es lo que pide la pregunta de investigación ("sin
  degradar de forma significativa"). Un modelo anti-sesgo que baja el nDCG dentro de esa tolerancia y sube el
  `acierta tail` cuenta como éxito.
- **Para el informe del Midterm:** mencionar el problema y las dos opciones como trabajo futuro de la
  evaluación, con las cifras de arriba.

## Si se adopta

- Se agrega una tarea a F4 (con issue) para integrar la opción elegida al runner (`src/eval/runner.py`), con
  bootstrap por usuario como el resto.
- Las comparaciones de F8–F10 la reportan con varias semillas y el test pareado de F4.4.
- Este ADR pasa a "decidida" con la variante y los parámetros elegidos.
