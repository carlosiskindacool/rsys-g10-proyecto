# Costo de cómputo de SASRec (F5.2)

_Generado por `src/report/sequential_cost.py`. Todas las cifras salen del código. Pesos aleatorios: se mide el costo, no la calidad._

## Cómo se mide

- Modelo: d=64, 2 cabezas, 2 capas, 56.512 ítems; batch 256; dispositivo `cpu` (arm64, 10 núcleos).
- Muestra: 2,000 usuarios elegibles al azar (seed 42), 689,217 puntos de decisión de train.
- Paso = adelante + atrás (+ Adam); mediana de 8 pasos tras 2 de calentamiento, cada variante en un proceso propio. Memoria = pico de RSS del proceso (incluye ~la base de torch); «+paso» es el pico menos el RSS justo antes del primer paso.
- Variantes de salida: **full** = softmax sobre el catálogo completo con lo ya escuchado oculto; **sampled** = objetivo + 1,000 negativos uniformes por ejemplo (sin lo ya escuchado); **encoder** = solo el codificador (para aislar la salida).

## Un paso de entrenamiento

| Configuración | Adelante+atrás (ms) | Paso con Adam (ms) | Pico RSS (MB) | +paso (MB) |
|---|---|---|---|---|
| W=50 · full | 76 | 79 | 982 | 467 |
| W=50 · sampled | 73 | 76 | 932 | 417 |
| W=50 · encoder | 56 | 59 | 801 | 286 |
| W=200 · full | 352 | 356 | 2,058 | 1,539 |
| W=200 · sampled | 352 | 356 | 2,011 | 1,492 |
| W=200 · encoder | 332 | 336 | 1,877 | 1,358 |

Armar un batch en el `TrainLoader` (CPU, un hilo): W=50: 4 ms, W=200: 4 ms.

## Época extrapolada

Puntos de decisión por usuario (todos los elegibles, `n_train − 1`): **344**. Época = una pasada por todos los puntos de decisión de los usuarios de la muestra; tiempo = pasos × (paso con Adam + armado del batch, sin solaparlos), variante **full**.

| Muestra | Puntos de decisión | Pasos (batch 256) | Época W=50 (h) | Época W=200 (h) |
|---|---|---|---|---|
| 10,000 usuarios | 3,444,236 | 13,454 | 0.3 | 1.3 |
| 20,000 usuarios | 6,888,473 | 26,908 | 0.6 | 2.7 |
| 115,779 usuarios | 39,877,024 | 155,770 | 3.6 | 15.6 |

**Regla para la muestra:** la mayor de 10,000–20,000 usuarios cuya época con W=200 (la ventana más grande a explorar en F5.3) dura ≤ 2 h → **10,000**.

**Elegido en `config/data.yaml`:** W=50 (provisoria; se fija en F5.3 sobre validation) y `sequential.n_users = 10,000` → ~3,444,236 puntos por época, ~0.3 h por época con la variante completa. Para iterar hiperparámetros se puede acotar la época con `TrainLoader(limit=...)`.

## Memoria del SequenceStore (todos los usuarios elegibles)

| Medida | Valor |
|---|---|
| Usuarios | 115,779 |
| Eventos (hasta `val_end`) | 214,520,025 |
| Arreglos del store | 1.00 GB |
| Puntos de decisión | 39,877,024 (0.30 GB) |
| Pico RSS al cargar | 5.11 GB |
| Pico RSS con los puntos | 5.11 GB |
| Tiempo de carga / de puntos | 2 s / 1 s |

## ¿Candidatos o catálogo completo?

Regla: si la variante completa cabe en memoria (pico < 8 GB) y la capa de salida no es más de 50% del tiempo del paso, se usan todos los ítems; si no, se muestrea.

| Ventana | full (ms) | sampled (ms) | encoder (ms) | Salida / paso (full) | Pico full (GB) | Pico sampled (GB) | full / sampled |
|---|---|---|---|---|---|---|---|
| W=50 | 79 | 76 | 59 | 26% | 0.96 | 0.91 | 1.04× |
| W=200 | 356 | 356 | 336 | 6% | 2.01 | 1.96 | 1.00× |

**Decisión: no se usan candidatos, medido.** La variante completa cabe en memoria y la capa de salida no domina el paso en ninguna de las dos ventanas. El baseline y el SQN rankean y entrenan sobre los 56.512 ítems, sin muestrear negativos.
