# Frontera calidad–desajuste del re-ranking por mediana (F12.2)

Generado por `python -m src.report.reranking_frontier` a partir de las corridas de `python -m src.rerank.run --config reports/f121/rerank.yaml`. Solo validation: 115,779 usuarios, catálogo completo menos lo escuchado antes del corte, Top-10. Popularidad, perfiles, grupos y quintiles se calculan solo con train. Test no se leyó.

## Diseño fijado antes de los resultados

- Objetivo por usuario, exacto dentro del pool: suma q − λ·|mediana(P(lista)) − m_u| / m_u. q es el softmax de los logits supervisados **condicional al pool Top-100**; no es una probabilidad calibrada. Las listas no pueden incluir ítems fuera del pool.
- Grilla fija en la configuración: λ ∈ {0, 0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.3, 1}. λ=0 reproduce la base canónica del pool (verificado al correr). Como q depende de cada modelo, un mismo λ no tiene el mismo efecto en SASRec y SQN.
- Calidad competitiva (ADR-010): caída relativa de nDCG@10 ≤ 5% frente a SASRec (SASRec_eval), global y en niche, middle y mainstream. Es un criterio práctico, no una prueba de no inferioridad.
- Selección por modelo: entre los λ que cumplen las cuatro restricciones, menor mediana global de |Δ_u|; en empate, mayor nDCG global y luego menor λ. Si ningún λ cumple, se declara y no se relaja el umbral.

## Selección

| modelo | λ elegido | λ que cumplen | en el borde superior | Mediana \|Δ\| (%) ↓ | nDCG@10 ↑ | Caída relativa global |
|---|---|---|---|---|---|---|
| WeightedCE | 0.05 | 7 | no | 6.3533 | 0.1951 | 0.0389 |

- **WeightedCE:** λ=0.05 cumple las cuatro restricciones con la menor mediana global de |Δ_u| entre 7 λ admisibles.

![Frontera](figures/reranking_frontier.png)

Cada curva recorre la grilla de λ de un modelo. La estrella es la referencia de calidad; la línea punteada, el umbral de caída relativa; el anillo, el λ elegido.

## Frontera global

### WeightedCE + re-ranking

| λ | nDCG@10 ↑ | Recall@10 ↑ | Mediana \|Δ\| (%) ↓ | Mediana Δ (%) [ref. 0] | p25 Δ (%) | p75 Δ (%) | % listas cambiadas | Ítems reemplazados (media) | Caída relativa global | Cumple las 4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.2027 | 0.0987 | 52.6443 | 11.5208 | -34.9338 | 96.0073 | 0.0000 | 0.0000 | 0.0015 | sí |
| 0.001 | 0.2023 | 0.0985 | 48.2563 | 7.3835 | -31.8384 | 84.8416 | 13.3858 | 0.2027 | 0.0035 | sí |
| 0.003 | 0.2015 | 0.0981 | 43.3673 | 4.3600 | -28.0125 | 73.3225 | 26.5109 | 0.4328 | 0.0074 | sí |
| 0.01 | 0.1996 | 0.0971 | 31.8624 | 1.3276 | -20.0644 | 48.5820 | 48.3464 | 0.9008 | 0.0166 | sí |
| 0.02 | 0.1980 | 0.0960 | 20.4147 | 0.5691 | -12.8386 | 29.2244 | 62.7627 | 1.3201 | 0.0247 | sí |
| 0.03 | 0.1967 | 0.0952 | 13.2476 | 0.3438 | -8.5545 | 18.2327 | 70.7918 | 1.6142 | 0.0308 | sí |
| 0.05 | 0.1951 | 0.0940 | 6.3533 | 0.1535 | -4.6499 | 8.0346 | 79.8245 | 2.0181 | 0.0389 | sí |
| 0.1 | 0.1926 | 0.0919 | 2.2105 | 0.0461 | -1.9058 | 2.5202 | 89.4065 | 2.5641 | 0.0514 | no |
| 0.3 | 0.1895 | 0.0895 | 0.6763 | 0.0084 | -0.6448 | 0.7099 | 96.7015 | 3.1238 | 0.0667 | no |
| 1 | 0.1877 | 0.0880 | 0.2919 | 0.0000 | -0.2951 | 0.2889 | 98.7105 | 3.3430 | 0.0752 | no |

Referencia SASRec (SASRec_eval): all nDCG 0.2030, mediana |Δ| 54.7699%; niche nDCG 0.2041, mediana |Δ| 56.5136%; middle nDCG 0.2106, mediana |Δ| 54.9795%; mainstream nDCG 0.1943, mediana |Δ| 53.0196%.

## Por grupo de usuario

Mismos λ en cada grupo; la caída relativa se mide contra SASRec del mismo grupo. Grupo × quintil de historial está en `reranking_frontier_scopes.csv`.

### WeightedCE + re-ranking

| grupo | λ | nDCG@10 ↑ | Mediana \|Δ\| (%) ↓ | Mediana Δ (%) [ref. 0] | % listas cambiadas | Caída relativa | Cumple |
|---|---|---|---|---|---|---|---|
| mainstream | 0 | 0.1943 | 51.3662 | 10.4905 | 0.0000 | 0.0001 | sí |
| mainstream | 0.001 | 0.1940 | 47.7477 | 7.0358 | 11.1160 | 0.0016 | sí |
| mainstream | 0.003 | 0.1935 | 43.3416 | 4.3534 | 23.2503 | 0.0043 | sí |
| mainstream | 0.01 | 0.1921 | 32.5148 | 1.4565 | 45.3580 | 0.0115 | sí |
| mainstream | 0.02 | 0.1907 | 21.1891 | 0.7100 | 60.7934 | 0.0185 | sí |
| mainstream | 0.03 | 0.1897 | 13.8528 | 0.4403 | 69.2742 | 0.0237 | sí |
| mainstream | 0.05 | 0.1882 | 6.6499 | 0.2080 | 78.6956 | 0.0314 | sí |
| mainstream | 0.1 | 0.1856 | 2.2822 | 0.0688 | 88.8659 | 0.0450 | sí |
| mainstream | 0.3 | 0.1821 | 0.6846 | 0.0129 | 96.5045 | 0.0626 | no |
| mainstream | 1 | 0.1805 | 0.2913 | 0.0000 | 98.6396 | 0.0713 | no |
| middle | 0 | 0.2100 | 52.0938 | 9.8621 | 0.0000 | 0.0031 | sí |
| middle | 0.001 | 0.2097 | 47.4297 | 5.8528 | 14.3860 | 0.0046 | sí |
| middle | 0.003 | 0.2089 | 42.4111 | 3.1071 | 27.7486 | 0.0085 | sí |
| middle | 0.01 | 0.2067 | 30.6381 | 0.8849 | 49.8096 | 0.0186 | sí |
| middle | 0.02 | 0.2048 | 19.2108 | 0.3703 | 63.7784 | 0.0279 | sí |
| middle | 0.03 | 0.2034 | 12.3623 | 0.2298 | 71.6322 | 0.0344 | sí |
| middle | 0.05 | 0.2014 | 5.7779 | 0.1093 | 80.4524 | 0.0440 | sí |
| middle | 0.1 | 0.1987 | 2.0357 | 0.0309 | 89.6536 | 0.0569 | no |
| middle | 0.3 | 0.1955 | 0.6356 | 0.0109 | 96.8440 | 0.0717 | no |
| middle | 1 | 0.1938 | 0.2741 | 0.0000 | 98.7977 | 0.0799 | no |
| niche | 0 | 0.2038 | 55.0704 | 14.1703 | 0.0000 | 0.0011 | sí |
| niche | 0.001 | 0.2032 | 49.7645 | 9.4415 | 14.6555 | 0.0043 | sí |
| niche | 0.003 | 0.2022 | 44.4857 | 5.7208 | 28.5337 | 0.0093 | sí |
| niche | 0.01 | 0.2001 | 32.3685 | 1.7373 | 49.8717 | 0.0193 | sí |
| niche | 0.02 | 0.1985 | 20.9477 | 0.7098 | 63.7162 | 0.0274 | sí |
| niche | 0.03 | 0.1971 | 13.6054 | 0.3954 | 71.4689 | 0.0340 | sí |
| niche | 0.05 | 0.1957 | 6.5993 | 0.1628 | 80.3254 | 0.0409 | sí |
| niche | 0.1 | 0.1935 | 2.3238 | 0.0423 | 89.7002 | 0.0517 | no |
| niche | 0.3 | 0.1907 | 0.7148 | 0.0000 | 96.7559 | 0.0655 | no |
| niche | 1 | 0.1890 | 0.3116 | 0.0000 | 98.6941 | 0.0740 | no |

## Comparaciones pareadas del punto elegido

Diferencia elegido − referencia, IC bootstrap por usuario. Mide variación entre usuarios, no entre semillas ni entrenamientos. Las diferencias de medianas son mediana(B) − mediana(A); |Δ| y Δ en pp.

### Frente a la base del mismo pool (λ=0): efecto del re-ranking

| modelo | λ | ámbito | medida | diferencia | IC bajo | IC alto | usuarios |
|---|---|---|---|---|---|---|---|
| WeightedCE | 0.05 | all | ndcg | -0.0076 | -0.0079 | -0.0073 | 115779 |
| WeightedCE | 0.05 | all | recall | -0.0048 | -0.0051 | -0.0045 | 115779 |
| WeightedCE | 0.05 | all | abs_delta_median | -46.2910 | -46.6263 | -45.9517 | 115779 |
| WeightedCE | 0.05 | all | delta_median | -11.3673 | -12.0079 | -10.7194 | 115779 |
| WeightedCE | 0.05 | niche | ndcg | -0.0081 | -0.0086 | -0.0076 | 38593 |
| WeightedCE | 0.05 | niche | abs_delta_median | -48.4711 | -49.2333 | -47.8131 | 38593 |
| WeightedCE | 0.05 | middle | ndcg | -0.0086 | -0.0091 | -0.0082 | 38593 |
| WeightedCE | 0.05 | middle | abs_delta_median | -46.3159 | -46.8939 | -45.7683 | 38593 |
| WeightedCE | 0.05 | mainstream | ndcg | -0.0061 | -0.0065 | -0.0056 | 38593 |
| WeightedCE | 0.05 | mainstream | abs_delta_median | -44.7163 | -45.2349 | -44.1164 | 38593 |

### Frente a SASRec (SASRec_eval): referencia de calidad, global

| modelo | λ | ámbito | medida | diferencia | IC bajo | IC alto | usuarios |
|---|---|---|---|---|---|---|---|
| WeightedCE | 0.05 | all | ndcg | -0.0079 | -0.0084 | -0.0075 | 115779 |
| WeightedCE | 0.05 | all | recall | -0.0051 | -0.0055 | -0.0047 | 115779 |
| WeightedCE | 0.05 | all | abs_delta_median | -48.4166 | -48.7654 | -48.0719 | 115779 |
| WeightedCE | 0.05 | all | delta_median | -12.7202 | -13.3840 | -12.0709 | 115779 |

`reranking_frontier_paired.csv` incluye todas las medidas, regiones y grupos.

## Calidad por región de ítems (λ=0 y λ elegido)

Head/middle/tail son regiones de ítems por masa de reproducciones de train; se usan para leer calidad observada, no como cuotas ni objetivo.

| modelo | λ | región | nDCG@10 ↑ | Recall micro@10 ↑ | usuarios con relevantes |
|---|---|---|---|---|---|
| WeightedCE | 0 | head | 0.1207 | 0.0473 | 105208 |
| WeightedCE | 0 | middle | 0.0916 | 0.0369 | 99314 |
| WeightedCE | 0 | tail | 0.0665 | 0.0176 | 89638 |
| WeightedCE | 0.05 | head | 0.1143 | 0.0425 | 105208 |
| WeightedCE | 0.05 | middle | 0.0915 | 0.0367 | 99314 |
| WeightedCE | 0.05 | tail | 0.0638 | 0.0160 | 89638 |

## Pool, costo y casos límite

| modelo | N | usuarios | generación de candidatos (s) | re-ranking, toda la grilla (s) | ms por usuario (λ>0) | dispositivo |
|---|---|---|---|---|---|---|
| WeightedCE | 100 | 115779 | 97.2514 | 477.6364 | 0.4547 | cpu |

Perfiles con mediana de historial inválida (conservan la base, Δ indefinido): WeightedCE 0.

## Alcance

- La optimalidad cubre el objetivo aditivo dentro del pool declarado; no es optimalidad de nDCG ni del catálogo.
- Una semilla por modelo base; los intervalos bootstrap no sustituyen réplicas de entrenamiento (F15).
- La mediana de la lista puede coincidir con la del historial aun con extremos distintos; |Δ_u| resume solo ese desajuste central.
- El re-ranking es un control de selección de lista, no RL ni la intervención central (SQN-Bias).

## Artefactos

`reports/reranking_frontier_{points,scopes,quality,paired,selection}.csv`, `reports/reranking_frontier.json` (hashes de checkpoints, candidatos, referencia, configuración y cohorte) y la figura. Listas, métricas por usuario y detalles del optimizador permanecen en `data/processed/runs/f121/rerank`.
