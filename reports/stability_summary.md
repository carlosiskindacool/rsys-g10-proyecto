# Estabilidad, recompensa y ruido con las corridas existentes (F7.2)

_Generado por `src/report/stability_summary.py`. No entrena: reutiliza corridas y reportes existentes. Todo en el corte `val`; `test` no se consulta._

## Fuentes

| Corrida | Pérdida | Recompensa | γ | Usuarios train / val | Épocas | Semilla | history.json (md5) |
|---|---|---|---|---|---|---|---|
| SQN-B | sqn_next_item_cross_entropy+td (swap) | {'discover': 1.0, 'relisten': 2.0} | 0.5 | 10,000 / 5,000 | 20 | 42 | `c2492a6c641270a43f0db5860a7371ae` |
| SASRec | next_item_cross_entropy | — | — | 10,000 / 5,000 | 10 | 42 | `9f8e407f30fcad0b008f2168b24711ce` |

Huella del split: SQN-B `acc206cba619c281738a7c159dc7bb50`, SASRec `acc206cba619c281738a7c159dc7bb50`. Con Double Q swap cada red recibe la mitad de las actualizaciones; por eso SQN-B usa el doble de épocas y las curvas se grafican por **actualizaciones por red** (ADR-008).

## 1. Estabilidad de SQN-B

![pérdidas](figures/fig19_estab_perdidas.png)

![escala de Q](figures/fig20_estab_escala_q.png)

![gradientes](figures/fig21_estab_gradientes.png)

Promedio de los registros de cada época (pérdidas, Q) y mediana de sus sondas (gradientes):

| Época | Act./red | L_s | L_Q | Q(s,a) medio | Q(s,a) p99 | Q_target(s',a*) | max Q_online(s') | gap online−target | ‖∇L_Q‖/‖∇L_s‖ | coseno | % sondas cos<0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 3,400 | 8.197 | 1.012 | 2.647 | 4.094 | 2.737 | 4.829 | 2.093 | 1.04 | -0.09 | 80% |
| 2 | 6,800 | 6.442 | 0.756 | 2.849 | 4.405 | 2.740 | 5.464 | 2.724 | 0.90 | -0.06 | 93% |
| 3 | 10,200 | 6.159 | 0.687 | 2.897 | 4.368 | 2.820 | 5.452 | 2.632 | 0.82 | -0.17 | 97% |
| 4 | 13,600 | 6.016 | 0.638 | 2.902 | 4.330 | 2.820 | 5.390 | 2.571 | 0.78 | -0.23 | 96% |
| 5 | 17,000 | 5.925 | 0.610 | 2.945 | 4.331 | 2.902 | 5.399 | 2.497 | 0.74 | -0.26 | 98% |
| 6 | 20,400 | 5.859 | 0.580 | 2.984 | 4.329 | 2.973 | 5.404 | 2.431 | 0.73 | -0.24 | 95% |
| 7 | 23,800 | 5.809 | 0.558 | 3.009 | 4.327 | 3.021 | 5.386 | 2.364 | 0.71 | -0.25 | 92% |
| 8 | 27,200 | 5.766 | 0.537 | 3.021 | 4.313 | 3.040 | 5.365 | 2.325 | 0.68 | -0.23 | 88% |
| 9 | 30,600 | 5.732 | 0.522 | 3.026 | 4.292 | 3.049 | 5.355 | 2.306 | 0.67 | -0.23 | 89% |
| 10 | 34,000 | 5.704 | 0.512 | 3.074 | 4.322 | 3.142 | 5.384 | 2.241 | 0.68 | -0.19 | 88% |
| 11 | 37,400 | 5.678 | 0.499 | 3.083 | 4.313 | 3.159 | 5.371 | 2.211 | 0.67 | -0.21 | 86% |
| 12 | 40,800 | 5.656 | 0.491 | 3.108 | 4.332 | 3.207 | 5.385 | 2.178 | 0.65 | -0.19 | 86% |
| 13 | 44,200 | 5.636 | 0.481 | 3.108 | 4.319 | 3.206 | 5.375 | 2.169 | 0.64 | -0.24 | 90% |
| 14 | 47,600 | 5.619 | 0.475 | 3.124 | 4.327 | 3.237 | 5.388 | 2.151 | 0.64 | -0.18 | 80% |
| 15 | 51,000 | 5.603 | 0.464 | 3.132 | 4.317 | 3.251 | 5.380 | 2.129 | 0.64 | -0.23 | 82% |
| 16 | 54,400 | 5.591 | 0.457 | 3.142 | 4.320 | 3.271 | 5.385 | 2.115 | 0.64 | -0.20 | 76% |
| 17 | 57,800 | 5.577 | 0.452 | 3.171 | 4.339 | 3.328 | 5.405 | 2.076 | 0.65 | -0.17 | 82% |
| 18 | 61,200 | 5.565 | 0.448 | 3.180 | 4.349 | 3.346 | 5.416 | 2.070 | 0.65 | -0.15 | 79% |
| 19 | 64,600 | 5.554 | 0.446 | 3.191 | 4.352 | 3.368 | 5.432 | 2.064 | 0.64 | -0.20 | 83% |
| 20 | 68,000 | 5.544 | 0.440 | 3.209 | 4.364 | 3.403 | 5.450 | 2.046 | 0.61 | -0.19 | 79% |

Referencias de escala: **E[r]/(1−γ) ≈ 3.05** (media de la recompensa de los datos 1.524) y **cota r_max/(1−γ) = 4.0**.

**Observación.**

- La corrida no diverge: todas las pérdidas son finitas y termina con estado `ok`.
- L_Q baja de 1.012 (época 1) a 0.440 (época 20); L_s de 8.197 a 5.544.
- Q(s,a) medio sube de 2.647 a 3.209: en la última época queda sobre la referencia E[r]/(1−γ) y bajo la cota. Su p99 (4.36) queda sobre la cota.
- max Q_online(s') medio termina en 5.45 (1.36 × cota), con un gap online−target de 2.05: el `max` sobre el catálogo tiende a elegir valores sobreestimados (sesgo de sobreestimación del max).
- En la última época ‖∇L_Q‖/‖∇L_s‖ = 0.61 y el coseno mediano es -0.19 (79% de sondas negativas).

**Interpretación acotada.** Que las pérdidas bajen y nada diverja no certifica que Q converja: Q(s,a) medio y su referencia E[r]/(1−γ) son promedios, y la referencia supone que la recompensa futura media es la de los datos. La media de la recompensa del log es constante porque las recompensas de B son fijas en los datos (1 o 2): no mide mejora de política.

## 2. Rendimiento en validación (separado)

![nDCG](figures/fig22_estab_ndcg.png)

SQN-B elige la época 17 con nDCG@10 0.2060; SASRec la época 8 con 0.2049, en la misma muestra fija de 5,000 usuarios. Diferencia: +0.0011. Una semilla por modelo, así que esta diferencia no separa método de ruido de entrenamiento: como referencia, en el protocolo corto de §4 dos semillas de SASRec difieren en 0.0014 de nDCG@10 (sqn_stability_paper.md).

## 3. Estabilidad por recompensa en el piloto de #54

Presupuesto acotado del piloto (768 actualizaciones por corrida; protocolo en [`reward_study.md`](reward_study.md)), una semilla; los valores no son comparables en escala con la corrida completa. Columnas de estabilidad, después rendimiento.

| Caso | α | CE (última ventana) | TD (última ventana) | max Q p99 / cota | max ‖∇‖ | rango de r medio | nDCG@10 |
|---|---|---|---|---|---|---|---|
| B | 0.000 | 10.010 | 1.093 | 0.87 | 2.09 | 1.510–1.523 | 0.0155 |
| relative_clipped_5pct | 0.110 | 9.995 | 1.062 | 0.88 | 2.02 | 1.442–1.455 | 0.0159 |
| relative_clipped_15pct | 0.329 | 9.904 | 0.940 | 0.85 | 1.89 | 1.306–1.321 | 0.0177 |
| symmetric_ratio_5pct | 0.177 | 9.970 | 1.006 | 0.85 | 2.02 | 1.442–1.455 | 0.0162 |
| symmetric_ratio_15pct | 0.531 | 9.918 | 0.927 | 0.86 | 1.89 | 1.307–1.322 | 0.0168 |

Las 5 corridas completaron el mismo número de actualizaciones. Q p99 supera la cota en: ninguna. El error TD de la última ventana va de 0.927 a 1.093 (B: 1.093); las variantes con penalización tienen recompensa media menor que B. El rango de r medio es el de recompensas fijas por ventana, no una mejora de política. Fuente: `reports/f54_pilot/{training,results}.csv`.

## 4. Recompensa y placebo frente al ruido entre semillas (F6.4.1)

Efecto del contenido de la recompensa = candidata − placebo (re-escuchas permutadas, misma media y varianza). Ruido = SASRec con otra semilla − SASRec. Se distingue del ruido si es mayor en valor absoluto; diferencias dentro de dos unidades de redondeo de la tabla de origen se marcan `empate`. Son corridas cortas de F6.4.1, no la corrida SQN-B de §1. Candidata y placebo comparten semilla, así que la referencia de ruido es conservadora; con una semilla por lado es una señal, no una prueba.

**[`sqn_stability_paper.md`](sqn_stability_paper.md)** — Double Q `swap` (ADR-008, como SQN-B), 1.000 usuarios, 10 épocas. Ruido: `SASRec s43` − `SASRec`.

| Candidata | nDCG: candidata − placebo | ruido | ¿supera? | %ΔMedian (pp): candidata − placebo | ruido | ¿supera? |
|---|---|---|---|---|---|---|
| A | -0.0152 | -0.0014 | sí | +26.0 | +2.6 | sí |
| B | -0.0004 | -0.0014 | no | -7.0 | +2.6 | sí |
| C | +0.0005 | -0.0014 | no | -1.5 | +2.6 | no |
| D | +0.0005 | -0.0014 | no | -0.9 | +2.6 | no |
| E | -0.0006 | -0.0014 | no | -1.2 | +2.6 | no |

Superan el ruido en nDCG: 1 de 5 (empates: 0); en %ΔMedian: 2 de 5 (empates: 0).

**[`sqn_stability.md`](sqn_stability.md)** — copia sincronizada `target` (F6.2), 1.000 usuarios, 5 épocas. Ruido: `SASRec s43` − `SASRec`.

| Candidata | nDCG: candidata − placebo | ruido | ¿supera? | %ΔMedian (pp): candidata − placebo | ruido | ¿supera? |
|---|---|---|---|---|---|---|
| A | -0.0087 | -0.0014 | sí | +6.3 | +2.6 | sí |
| B | -0.0007 | -0.0014 | no | -4.6 | +2.6 | sí |
| C | +0.0003 | -0.0014 | no | -5.8 | +2.6 | sí |
| D | -0.0016 | -0.0014 | empate | +2.5 | +2.6 | empate |
| E | +0.0001 | -0.0014 | no | -0.1 | +2.6 | no |

Superan el ruido en nDCG: 1 de 5 (empates: 1); en %ΔMedian: 3 de 5 (empates: 1).

Las diferencias se calculan desde las tablas redondeadas y pueden diferir en una décima de las tablas de atribución originales.

## Límites

- Una semilla por corrida. El bootstrap por usuario no reemplaza réplicas entre semillas (#70).
- Solo validación; la muestra de selección de 5.000 usuarios no es la cohorte completa.
- No hay nuevo barrido: §3 y §4 reutilizan reportes ya generados por código.
- E[r]/(1−γ) y la cota son referencias de escala; ninguna afirma convergencia.
