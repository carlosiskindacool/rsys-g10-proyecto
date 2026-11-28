# Comparaciones pareadas entre modelos (F4.4)

_Generado por `src/report/significance.py` (1000 remuestreos, semilla 0). Todas las cifras salen del código._

## Cómo leer las tablas

- Cada fila compara los dos modelos **sobre los mismos usuarios**. La columna B − A es la diferencia del estadístico con que se reporta la métrica: media para nDCG, Recall y ARP, mediana para %ΔMedian.
- **IC 95 %**: bootstrap pareado sobre usuarios. Si no contiene el 0, la diferencia no se explica por qué usuarios tocaron.
- **p (Wilcoxon)**: test de rangos con signo sobre las diferencias por usuario. Descarta los usuarios con diferencia 0. En %ΔMedian contrasta las diferencias por usuario, no la diferencia de medianas, así que puede discrepar del IC: para esa métrica manda el IC.
- Ninguno de los dos mide la variación entre **entrenamientos**: con una sola semilla por modelo, una diferencia significativa aquí puede no repetirse con otra semilla (F15).

## H1 (split aleatorio)

### MostPopular frente a Random

115,780 usuarios en común.

| Métrica | Random | MostPopular | MostPopular − Random | IC 95 % | excluye 0 | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| nDCG@10 | 0.0016 | 0.0481 | +0.0466 | [+0.0460, +0.0472] | sí | < 0,0001 |
| Recall@10 | 0.0002 | 0.0070 | +0.0068 | [+0.0067, +0.0070] | sí | < 0,0001 |
| ARP@10 | 3,522 | 139,131 | +135,609 | [+135,563, +135,653] | sí | < 0,0001 |
| Median %ΔMedian | -81.4% | 1,476.0% | +1,557.4 pp | [+1,552.0 pp, +1,563.0 pp] | sí | < 0,0001 |

### ItemKNN frente a MostPopular

115,780 usuarios en común.

| Métrica | MostPopular | ItemKNN | ItemKNN − MostPopular | IC 95 % | excluye 0 | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| nDCG@10 | 0.0481 | 0.4723 | +0.4241 | [+0.4224, +0.4259] | sí | < 0,0001 |
| Recall@10 | 0.0070 | 0.1143 | +0.1073 | [+0.1064, +0.1081] | sí | < 0,0001 |
| ARP@10 | 139,131 | 22,616 | -116,515 | [-116,633, -116,389] | sí | < 0,0001 |
| Median %ΔMedian | 1,476.0% | 63.8% | -1,412.2 pp | [-1,418.0 pp, -1,406.8 pp] | sí | < 0,0001 |

### ItemKNN(k=50) frente a ItemKNN

115,780 usuarios en común.

| Métrica | ItemKNN | ItemKNN(k=50) | ItemKNN(k=50) − ItemKNN | IC 95 % | excluye 0 | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| nDCG@10 | 0.4723 | 0.4826 | +0.0103 | [+0.0096, +0.0110] | sí | < 0,0001 |
| Recall@10 | 0.1143 | 0.1157 | +0.0014 | [+0.0011, +0.0017] | sí | < 0,0001 |
| ARP@10 | 22,616 | 20,018 | -2,598 | [-2,641, -2,551] | sí | < 0,0001 |
| Median %ΔMedian | 63.8% | 48.2% | -15.6 pp | [-16.2 pp, -14.9 pp] | sí | < 0,0001 |

## Split temporal, corte test

### MostPopular frente a Random

115,779 usuarios en común.

| Métrica | Random | MostPopular | MostPopular − Random | IC 95 % | excluye 0 | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| nDCG@10 | 0.0009 | 0.0206 | +0.0198 | [+0.0194, +0.0201] | sí | < 0,0001 |
| Recall@10 | 0.0002 | 0.0071 | +0.0069 | [+0.0067, +0.0071] | sí | < 0,0001 |
| ARP@10 | 3,171 | 123,887 | +120,715 | [+120,669, +120,762] | sí | < 0,0001 |
| Median %ΔMedian | -84.6% | 1,322.4% | +1,407.0 pp | [+1,402.7 pp, +1,412.2 pp] | sí | < 0,0001 |

### ItemKNN frente a MostPopular

115,779 usuarios en común.

| Métrica | MostPopular | ItemKNN | ItemKNN − MostPopular | IC 95 % | excluye 0 | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| nDCG@10 | 0.0206 | 0.0795 | +0.0589 | [+0.0579, +0.0599] | sí | < 0,0001 |
| Recall@10 | 0.0071 | 0.0505 | +0.0435 | [+0.0426, +0.0444] | sí | < 0,0001 |
| ARP@10 | 123,887 | 19,401 | -104,486 | [-104,584, -104,386] | sí | < 0,0001 |
| Median %ΔMedian | 1,322.4% | 46.5% | -1,275.9 pp | [-1,281.3 pp, -1,271.3 pp] | sí | < 0,0001 |

### ItemKNN(k=50) frente a ItemKNN

115,779 usuarios en común.

| Métrica | ItemKNN | ItemKNN(k=50) | ItemKNN(k=50) − ItemKNN | IC 95 % | excluye 0 | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| nDCG@10 | 0.0795 | 0.0775 | -0.0020 | [-0.0024, -0.0015] | sí | < 0,0001 |
| Recall@10 | 0.0505 | 0.0506 | +0.0000 | [-0.0004, +0.0004] | no | < 0,0001 |
| ARP@10 | 19,401 | 17,219 | -2,182 | [-2,219, -2,144] | sí | < 0,0001 |
| Median %ΔMedian | 46.5% | 32.4% | -14.1 pp | [-14.7 pp, -13.6 pp] | sí | < 0,0001 |

### SASRec frente a ItemKNN

115,779 usuarios en común.

| Métrica | ItemKNN | SASRec | SASRec − ItemKNN | IC 95 % | excluye 0 | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| nDCG@10 | 0.0795 | 0.1946 | +0.1151 | [+0.1135, +0.1165] | sí | < 0,0001 |
| Recall@10 | 0.0505 | 0.0943 | +0.0437 | [+0.0427, +0.0448] | sí | < 0,0001 |
| ARP@10 | 19,401 | 16,824 | -2,577 | [-2,673, -2,482] | sí | < 0,0001 |
| Median %ΔMedian | 46.5% | 8.6% | -37.9 pp | [-38.7 pp, -36.9 pp] | sí | < 0,0001 |

### SQN frente a SASRec

115,779 usuarios en común.

| Métrica | SASRec | SQN | SQN − SASRec | IC 95 % | excluye 0 | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| nDCG@10 | 0.1946 | 0.1961 | +0.0015 | [+0.0010, +0.0020] | sí | < 0,0001 |
| Recall@10 | 0.0943 | 0.0949 | +0.0006 | [+0.0001, +0.0011] | sí | < 0,0001 |
| ARP@10 | 16,824 | 17,162 | +338 | [+302, +372] | sí | < 0,0001 |
| Median %ΔMedian | 8.6% | 11.9% | +3.3 pp | [+2.8 pp, +3.8 pp] | sí | < 0,0001 |

