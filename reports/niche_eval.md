# Acierto en ítems de nicho: dos opciones de evaluación (propuesta ADR-009)

_Generado por `src/report/niche_eval.py` (k=10) desde las listas Top-K persistidas. Todas las cifras salen del código. Es material para decidir el enfoque de evaluación antes de F8; no es parte del protocolo oficial (ADR-007) ni elige ningún modelo._

La pregunta: el nDCG se mide contra escuchas que ya venían sesgadas hacia lo popular. Si un modelo anti-sesgo baja el nDCG, ¿es porque recomienda peor, o porque recomienda ítems de nicho que el test no premia? Contexto y referencias en [ADR-009](../docs/decisions/ADR-009-evaluacion-nicho.md) y [`docs/literature/evaluacion_sesgo_popularidad.md`](../docs/literature/evaluacion_sesgo_popularidad.md).

## Corte test

115,779 usuarios y 5,007,170 descubrimientos relevantes. Grupos de ítem y popularidad calculados solo con train.

### Composición: catálogo frente a lo que los usuarios descubren

| Grupo | % del catálogo | % de los descubrimientos del corte | popularidad mediana en train |
|---|---|---|---|
| head | 9.2% | 32.3% | 13,242 |
| middle | 18.9% | 26.7% | 4,827 |
| tail | 71.7% | 41.0% | 607 |

### Opción 1: acierto por grupo de popularidad

`% del top-10`: qué parte de las listas cae en cada grupo. `acierta`: fracción de los descubrimientos del grupo que el modelo puso en el top-10, sumando todos los usuarios (hit rate micro).

| Modelo | % del top-10 head | % del top-10 middle | % del top-10 tail | acierta head | acierta middle | acierta tail |
|---|---|---|---|---|---|---|
| Random | 8.9% | 18.8% | 72.1% | 0.02% | 0.02% | 0.02% |
| MostPopular | 100.0% | 0.0% | 0.0% | 1.33% | 0.00% | 0.00% |
| ItemKNN | 63.8% | 26.3% | 9.9% | 2.70% | 1.36% | 0.34% |
| ItemKNN(k=50) | 60.5% | 28.4% | 11.1% | 2.50% | 1.42% | 0.37% |
| SASRec | 50.7% | 27.4% | 21.9% | 4.60% | 3.60% | 1.74% |
| SQN | 51.6% | 27.0% | 21.3% | 4.66% | 3.62% | 1.76% |

### Opción 2: nDCG@10 con pesos por propensión (IPS)

Cada acierto pesa max(P(i), 1)^(−β), con P(i) la popularidad en train. β = 0 es el nDCG@10 del protocolo.

Peso de un acierto tail típico frente a uno head típico (popularidad mediana 607 frente a 13,242): β = 0.5: 4.7×, β = 1: 21.8×.

| Modelo | β = 0 | β = 0.5 | β = 1 |
|---|---|---|---|
| Random | 0.0009 | 0.0003 | 0.0002 |
| MostPopular | 0.0206 | 0.0027 | 0.0008 |
| ItemKNN | 0.0795 | 0.0420 | 0.0310 |
| ItemKNN(k=50) | 0.0775 | 0.0429 | 0.0322 |
| SASRec | 0.1946 | 0.1095 | 0.0806 |
| SQN | 0.1961 | 0.1102 | 0.0809 |

## Corte val

115,779 usuarios y 5,007,170 descubrimientos relevantes. Grupos de ítem y popularidad calculados solo con train.

### Composición: catálogo frente a lo que los usuarios descubren

| Grupo | % del catálogo | % de los descubrimientos del corte | popularidad mediana en train |
|---|---|---|---|
| head | 9.2% | 33.9% | 13,242 |
| middle | 18.9% | 27.6% | 4,827 |
| tail | 71.7% | 38.5% | 607 |

### Opción 1: acierto por grupo de popularidad

`% del top-10`: qué parte de las listas cae en cada grupo. `acierta`: fracción de los descubrimientos del grupo que el modelo puso en el top-10, sumando todos los usuarios (hit rate micro).

| Modelo | % del top-10 head | % del top-10 middle | % del top-10 tail | acierta head | acierta middle | acierta tail |
|---|---|---|---|---|---|---|
| Random | 8.9% | 18.8% | 72.1% | 0.02% | 0.02% | 0.02% |
| MostPopular | 100.0% | 0.0% | 0.0% | 1.28% | 0.00% | 0.00% |
| ItemKNN | 63.5% | 26.5% | 10.0% | 2.91% | 1.43% | 0.38% |
| ItemKNN(k=50) | 60.3% | 28.5% | 11.2% | 2.70% | 1.47% | 0.41% |
| SASRec | 52.2% | 27.7% | 20.2% | 4.76% | 3.62% | 1.79% |
| SQN | 52.9% | 27.3% | 19.8% | 4.80% | 3.66% | 1.82% |

### Opción 2: nDCG@10 con pesos por propensión (IPS)

Cada acierto pesa max(P(i), 1)^(−β), con P(i) la popularidad en train. β = 0 es el nDCG@10 del protocolo.

Peso de un acierto tail típico frente a uno head típico (popularidad mediana 607 frente a 13,242): β = 0.5: 4.7×, β = 1: 21.8×.

| Modelo | β = 0 | β = 0.5 | β = 1 |
|---|---|---|---|
| Random | 0.0008 | 0.0003 | 0.0002 |
| MostPopular | 0.0207 | 0.0028 | 0.0007 |
| ItemKNN | 0.0881 | 0.0487 | 0.0361 |
| ItemKNN(k=50) | 0.0854 | 0.0493 | 0.0372 |
| SASRec | 0.2030 | 0.1187 | 0.0884 |
| SQN | 0.2047 | 0.1196 | 0.0891 |

## Cómo leerlo

- **Opción 1** responde directo si el modelo acierta los descubrimientos de nicho que el usuario de verdad hizo. Si un modelo anti-sesgo sube su `% del top-10 tail` y también su `acierta tail`, esa cola larga no es al azar. No ve los ítems de nicho que le habrían gustado al usuario y nunca encontró.
- **Opción 2** resume en una cifra cómo puntuaría el modelo si el usuario se hubiera topado con todos los ítems por igual. Depende de β, que hay que fijar antes de ver F8, y los ítems muy raros agregan varianza.
- **Anclas**: MostPopular no acierta nada en tail; Random reparte las listas como el catálogo y casi no acierta. Bajar el sesgo solo cuenta como bueno si el acierto en tail sube, no solo la exposición (APLT).
- Una corrida por modelo, sin intervalos de confianza: con el enfoque decidido, la comparación final lleva bootstrap por usuario y varias semillas (F4.4).
