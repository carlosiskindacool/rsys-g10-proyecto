# Baseline secuencial DL: GRU4Rec vs SASRec

Entregable de **F0.2** ([#10](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/10)). Insumo
para que el equipo decida el encoder en **F0.3** ([#11](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/11)).
Preparado el 2026-11-01.

> **Decisión (2026-11-01): SASRec**, registrada en
> [`docs/decisions/ADR-001-baseline-dl.md`](../decisions/ADR-001-baseline-dl.md). La recomendación original
> era SASRec entrenado con cross-entropy sobre el catálogo completo y con el esquema de SQN (un estado → un
> siguiente ítem), con una **GRU** como plan B. Esquema, pérdida y ventana se fijan en F5.2–F5.3.

## 1. Qué le exigimos al encoder

El encoder es la pieza compartida entre el baseline secuencial (F5) y SQN (F6): mismo encoder, distinto
entrenamiento. Por eso no buscamos "el mejor modelo secuencial", sino uno que cumpla esto:

| Criterio | Por qué importa en este proyecto |
|---|---|
| Cercanía con SQN | Xin et al. (2020) definen SQN sobre un estado latente `s_t` producido por el encoder. Si usamos un encoder que el paper ya probó, nuestros resultados son comparables con los suyos. |
| Estado causal `s_t` | La cabeza Q necesita un estado que solo vea el pasado, y el siguiente estado `s_{t+1}`. Un modelo bidireccional (BERT4Rec) no lo da de forma natural. |
| Compatibilidad con Music4All-Onion | 56.512 ítems; secuencias por usuario (no sesiones) muy largas: mediana de 468 eventos, p90 de 5.543; ~80% de los eventos son re-escuchas. |
| Costo de implementación | Midterm el 6 nov y la meta incluye SQN base: el encoder tiene que estar funcionando en 1–2 días. |
| Costo de cómputo | Lo vamos a entrenar muchas veces: baseline, SQN y luego el estudio de rewards y variantes (F8–F10). |
| Riesgo de reproducibilidad | Una implementación incorrecta del baseline invalida la comparación Sequential vs SQN. |

## 2. Los dos modelos en breve

**GRU4Rec** (Hidasi et al., ICLR 2016). Red recurrente (GRU) que lee los ítems en orden y actualiza un estado
oculto; el estado en `t` puntúa el siguiente ítem. Diseñado para **sesiones** cortas de e-commerce, con
*session-parallel mini-batches* y pérdidas por ranking (BPR, TOP1). La versión mejorada (Hidasi &
Karatzoglou, CIKM 2018) agrega muestras negativas y las pérdidas BPR-max y TOP1-max; en la clase del curso,
eso mejora Recall@20 de 0,578 a 0,721 sobre RSC15 (`RSYS/material/clases/s10_c1_secu_deep_learning.pdf`,
p. 21 y 26).

**SASRec** (Kang & McAuley, ICDM 2018). Transformer con atención causal: cada posición atiende solo a las
anteriores, y la salida en `t` puntúa el siguiente ítem. Diseñado para **historiales por usuario**, con
secuencias de hasta 200 ítems en el paper. Calcula todas las posiciones en paralelo. En su paper entrena
~11× más rápido por época que Caser y ~18× más rápido que GRU4Rec+ en ML-1M con GPU.

Ambos aparecen en la clase de secuencias del curso
(`RSYS/material/clases/s10_c1_secu_deep_learning.pdf`, p. 1–31 GRU4Rec, p. 33 SASRec) y en la clase de SQN
(`RSYS/material/clases/s10_SSRL_recsys_2021.pdf`, p. 13).

## 3. Comparación

| Criterio | GRU (GRU4Rec) | SASRec |
|---|---|---|
| **Usado en SQN** | Sí, como "GRU" (hidden 64) | Sí (1 cabeza de atención) |
| **Base sin RL en SQN** (NDCG@10, compra / click) | RC15 0,320 / 0,228 · RetailRocket 0,400 / 0,188 | RC15 0,333 / 0,252 · RetailRocket 0,451 / 0,211 |
| **Con SQN** (NDCG@10, compra / click) | RC15 0,338 / 0,239 · RetailRocket 0,429 / 0,209 | RC15 0,344 / 0,258 · RetailRocket 0,481 / 0,228 |
| **Mejora relativa de SQN** | +5,0% a +11,5% | +2,6% a +8,2% |
| **Tipo de secuencia** | Pensado para sesiones cortas | Pensado para historiales por usuario |
| **Historiales largos** | Procesa paso a paso; el estado comprime todo el pasado; gradientes difíciles en secuencias muy largas | Ventana fija (p. ej. 50–200 últimos ítems); cuadrático en el largo, irrelevante para L ≤ 200 |
| **Estado para RL** | Estado oculto `h_t`: natural y barato | Salida del Transformer en `t` con máscara causal: igual de natural |
| **Implementación** | Muy simple (`nn.GRU` + embeddings + capa de salida) | Simple pero con más piezas: posiciones, máscara causal, bloques, dropout, layer norm |
| **Hiperparámetros** | Pocos: hidden, capas, dropout, lr | Más: largo máximo, bloques, cabezas, dropout, lr |
| **Riesgo de reproducibilidad** | Alto si se usa "GRU4Rec": Hidasi & Czapp (2023) muestran que las 6 reimplementaciones de terceros que revisaron tienen fallas o funciones faltantes. Bajo si se usa una GRU simple como en SQN | Medio: los resultados dependen mucho de la pérdida (ver abajo); con CE completa es un baseline fuerte y bien replicado |
| **Velocidad de entrenamiento** | Secuencial en el tiempo (cuDNN la acelera, pero no paraleliza posiciones) | Paralelo en posiciones; más rápido por época según el paper original |
| **Evidencia sobre sesgo de popularidad** | Benchmarks de sesiones reportan que GRU4Rec tiende poco a recomendar lo popular, también en música (verificar antes de citar) | Hay trabajos en música que lo mejoran agregando popularidad personalizada (Last.fm-1K) |

Cifras de SQN: Xin et al. (2020), tablas 2 y 3, verificadas en el PDF. Son datasets de e-commerce con
estados de 10 ítems y recompensas compra/click: sirven para comparar los modelos entre sí, no como predicción
de lo que pasará en Music4All.

Lectura de la tabla: **SASRec supera a la GRU en las 4 comparaciones de NDCG@10, tanto sin SQN como con
SQN**. La GRU gana más
en términos relativos porque parte de más abajo. Para nosotros importa más la base fuerte: el proyecto quiere
atribuir cambios de sesgo a la señal RL, y una base débil confunde "RL ayuda" con "el modelo base era malo".

## 4. Riesgos de cómputo (afectan a los dos)

**El tamaño de los logits manda.** Con 56.512 ítems y cross-entropy completa:

| Esquema de entrenamiento | Logits por batch (float32) |
|---|---|
| Estilo SQN: un estado → un siguiente ítem, batch 256 | 256 × 56.512 ≈ **58 MB** |
| Estilo SASRec original: pérdida en todas las posiciones, batch 256, L = 200 | 256 × 200 × 56.512 ≈ **11,6 GB** |

- El esquema de SQN es barato en memoria pero genera muchos ejemplos: cada posición de cada usuario es una
  muestra. Con 15.000 usuarios y sus últimas 200 escuchas son ~3M ejemplos por época.
- El esquema de todas las posiciones es más eficiente por ejemplo pero no cabe con CE completa. Hay que bajar
  el batch, calcular la pérdida solo en las últimas posiciones o usar softmax muestreado con muchos negativos.
- **Pérdida:** Klenitskiy & Vasilev (2023) muestran que SASRec con cross-entropy sobre todo el catálogo
  supera a BERT4Rec y al SASRec original, que usa una sola muestra negativa con BCE. Petrov & Macdonald (2023,
  gSASRec) muestran que entrenar con pocas muestras negativas vuelve al modelo sobreconfiado, y lo corrigen
  con más negativos y gBCE. Para nosotros: **CE completa** (es además lo que usa la cabeza supervisada de SQN)
  y, si no cabe, muestreo con muchos negativos. Nunca una sola muestra negativa.
- **Sesgo y muestreo:** cómo se muestrean los negativos cambia cuánto se penaliza lo popular. Es una variable
  que afecta directamente nuestras métricas de sesgo, así que el baseline y SQN deben usar exactamente la misma
  pérdida.
- **Hardware:** hay que confirmar si alguien tiene GPU. Las clases del curso usan Colab con GPU. En un
  MacBook (MPS) ambos modelos con `d = 64` entrenan sobre una muestra de usuarios, pero hay que medirlo en F5.2.

## 5. Otros modelos considerados

| Modelo | Por qué no como encoder principal |
|---|---|
| **BERT4Rec** | Bidireccional: no da un estado causal `s_t` para Q-learning sin cambiar su objetivo de entrenamiento. Además, SASRec con CE lo iguala o supera (Klenitskiy & Vasilev, 2023). |
| **Caser** | En SQN es el más débil en RetailRocket (NDCG@10 compra 0,305 vs 0,451 de SASRec). Las convoluciones sobre ventanas cortas no aprovechan historiales largos. |
| **NextItNet** | La mejor compra en RetailRocket con SQN (NDCG@10 0,503), pero las convoluciones dilatadas son más complejas de implementar y ajustar, y SQN usó el código de sus autores. Buena candidata para el paper final si sobra tiempo, no para el Midterm. |
| **gSASRec** | No es otra arquitectura: es SASRec con otra pérdida. Relevante solo si la CE completa no cabe en memoria. |

## 6. Lo que tiene que decidir el equipo (F0.3)

1. **Encoder:** SASRec (recomendado) o GRU.
2. **Esquema de entrenamiento:** estilo SQN (un estado → un siguiente ítem) o todas las posiciones. La
   recomendación es estilo SQN, porque es el que necesita la cabeza Q y evita el problema de memoria.
3. **Ventana de contexto:** SQN usa los últimos 10 ítems. Con historiales de mediana 468, proponemos probar
   50 y 200 en validation (F5.2).
4. **Pérdida:** CE completa sobre los 56.512 ítems (recomendado), igual para el baseline y para SQN.
5. **Hardware y muestra de usuarios:** quién entrena, dónde, y con cuántos usuarios (sugerido: 10–20k).

Estas decisiones dependen también de F1.3 (re-escuchas) y F1.4 (sesiones). Si el equipo decide trabajar con
sesiones cortas, el argumento a favor de la GRU se fortalece.

## Fuentes

- Xin, Karatzoglou, Arapakis & Jose (2020). *Self-Supervised Reinforcement Learning for Recommender
  Systems.* SIGIR. [arXiv:2006.05779](https://arxiv.org/abs/2006.05779). Tablas 2–3 y §4.1.4 verificadas en
  el PDF: estados de los últimos 10 ítems, embeddings de 64, recomendación desde la cabeza supervisada.
- Xin et al. (2022). *Supervised Advantage Actor-Critic for Recommender Systems.* WSDM.
  [arXiv:2111.03474](https://arxiv.org/abs/2111.03474). Señala que en SQN la cabeza Q solo se entrena con
  acciones positivas; propone SNQN (negativos muestreados) y SA2C. Relevante para F7.
- Hidasi, Karatzoglou, Baltrunas & Tikk (2016). *Session-based Recommendations with Recurrent Neural
  Networks.* ICLR.
- Hidasi & Karatzoglou (2018). *Recurrent Neural Networks with Top-k Gains for Session-based
  Recommendations.* CIKM.
- Kang & McAuley (2018). *Self-Attentive Sequential Recommendation.* ICDM.
  [arXiv:1808.09781](https://arxiv.org/abs/1808.09781).
- Hidasi & Czapp (2023). *The Effect of Third Party Implementations on Reproducibility.* RecSys.
  [arXiv:2307.14956](https://arxiv.org/abs/2307.14956). Implementación oficial:
  [github.com/hidasib/GRU4Rec](https://github.com/hidasib/GRU4Rec).
- Klenitskiy & Vasilev (2023). *Turning Dross Into Gold Loss: is BERT4Rec really better than SASRec?*
  RecSys. [arXiv:2309.07602](https://arxiv.org/abs/2309.07602).
- Petrov & Macdonald (2023). *gSASRec: Reducing Overconfidence in Sequential Recommendation Trained with
  Negative Sampling.* RecSys. [arXiv:2308.07192](https://arxiv.org/abs/2308.07192).
- Latifi, Mauro & Jannach (2021). *Session-aware Recommendation: A Surprising Quest for the
  State-of-the-art.* [arXiv:2011.03424](https://arxiv.org/abs/2011.03424). Tendencia de GRU4Rec a lo
  popular; leído solo en resumen, verificar antes de citar.
- *Exploring Popularity Bias in Session-based Recommendation* (2023).
  [arXiv:2312.07855](https://arxiv.org/abs/2312.07855). GRU4Rec en un dataset de música estratificado por
  popularidad; leído solo en resumen, verificar antes de citar.
- *Enhancing Sequential Music Recommendation with Personalized Popularity Awareness* (2024).
  [arXiv:2409.04329](https://arxiv.org/abs/2409.04329). SASRec en Last.fm-1K; también relevante para la
  discusión de re-escuchas (F1.3).
- Clases del curso: `RSYS/material/clases/s10_c1_secu_deep_learning.pdf` y
  `RSYS/material/clases/s10_SSRL_recsys_2021.pdf`.
