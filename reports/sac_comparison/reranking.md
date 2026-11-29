# Frontera calidad–desajuste del re-ranking por mediana (F12.2)

Generado por `python -m src.report.reranking_frontier` a partir de las corridas de `python -m src.rerank.run --config reports/sac_comparison/rerank.yaml`. Solo validation: 115,779 usuarios, catálogo completo menos lo escuchado antes del corte, Top-10. Popularidad, perfiles, grupos y quintiles se calculan solo con train. Test no se leyó.

## Diseño fijado antes de los resultados

- Objetivo por usuario, exacto dentro del pool: suma q − λ·|mediana(P(lista)) − m_u| / m_u. q es el softmax de los logits supervisados **condicional al pool Top-100**; no es una probabilidad calibrada. Las listas no pueden incluir ítems fuera del pool.
- Grilla fija en la configuración: λ ∈ {0, 0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.3, 1}. λ=0 reproduce la base canónica del pool (verificado al correr). Como q depende de cada modelo, un mismo λ no tiene el mismo efecto en SASRec y SQN.
- Calidad competitiva (ADR-010): caída relativa de nDCG@10 ≤ 5% frente a SASRec (SASRec_eval), global y en niche, middle y mainstream. Es un criterio práctico, no una prueba de no inferioridad.
- Selección por modelo: entre los λ que cumplen las cuatro restricciones, menor mediana global de |Δ_u|; en empate, mayor nDCG global y luego menor λ. Si ningún λ cumple, se declara y no se relaja el umbral.

## Selección

| modelo | λ elegido | λ que cumplen | en el borde superior | Mediana \|Δ\| (%) ↓ | nDCG@10 ↑ | Caída relativa global |
|---|---|---|---|---|---|---|
| SAC_Bias | 0.1 | 8 | no | 2.2132 | 0.1936 | 0.0464 |

- **SAC_Bias:** λ=0.1 cumple las cuatro restricciones con la menor mediana global de |Δ_u| entre 8 λ admisibles.

![Frontera](figures/reranking_frontier.png)

Cada curva recorre la grilla de λ de un modelo. La estrella es la referencia de calidad; la línea punteada, el umbral de caída relativa; el anillo, el λ elegido.

## Frontera global

### SAC_Bias + re-ranking

| λ | nDCG@10 ↑ | Recall@10 ↑ | Mediana \|Δ\| (%) ↓ | Mediana Δ (%) [ref. 0] | p25 Δ (%) | p75 Δ (%) | % listas cambiadas | Ítems reemplazados (media) | Caída relativa global | Cumple las 4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.2033 | 0.0991 | 54.5502 | 16.1290 | -33.0909 | 104.8043 | 0.0000 | 0.0000 | -0.0013 | sí |
| 0.001 | 0.2030 | 0.0990 | 50.6792 | 11.8244 | -30.2275 | 94.2166 | 12.7502 | 0.1777 | 0.0000 | sí |
| 0.003 | 0.2024 | 0.0987 | 45.8431 | 8.0795 | -26.8150 | 81.1424 | 26.0375 | 0.3986 | 0.0027 | sí |
| 0.01 | 0.2009 | 0.0978 | 33.6934 | 2.8704 | -18.7278 | 54.2528 | 48.6029 | 0.8769 | 0.0105 | sí |
| 0.02 | 0.1992 | 0.0969 | 21.5079 | 1.1791 | -11.5026 | 32.7636 | 62.9838 | 1.3098 | 0.0185 | sí |
| 0.03 | 0.1980 | 0.0960 | 13.6778 | 0.6544 | -7.6876 | 20.1538 | 71.1269 | 1.6171 | 0.0246 | sí |
| 0.05 | 0.1961 | 0.0947 | 6.4196 | 0.2819 | -4.2340 | 8.8288 | 80.1199 | 2.0357 | 0.0338 | sí |
| 0.1 | 0.1936 | 0.0928 | 2.2132 | 0.0835 | -1.7918 | 2.6578 | 89.5577 | 2.5869 | 0.0464 | sí |
| 0.3 | 0.1902 | 0.0900 | 0.6959 | 0.0172 | -0.6403 | 0.7505 | 96.7395 | 3.1419 | 0.0631 | no |
| 1 | 0.1884 | 0.0885 | 0.2948 | 0.0000 | -0.2877 | 0.3017 | 98.6846 | 3.3612 | 0.0719 | no |

Referencia SASRec (SASRec_eval): all nDCG 0.2030, mediana |Δ| 54.7686%; niche nDCG 0.2041, mediana |Δ| 56.5136%; middle nDCG 0.2106, mediana |Δ| 54.9795%; mainstream nDCG 0.1943, mediana |Δ| 53.0087%.

## Por grupo de usuario

Mismos λ en cada grupo; la caída relativa se mide contra SASRec del mismo grupo. Grupo × quintil de historial está en `reranking_frontier_scopes.csv`.

### SAC_Bias + re-ranking

| grupo | λ | nDCG@10 ↑ | Mediana \|Δ\| (%) ↓ | Mediana Δ (%) [ref. 0] | % listas cambiadas | Caída relativa | Cumple |
|---|---|---|---|---|---|---|---|
| mainstream | 0 | 0.1946 | 52.4961 | 13.1825 | 0.0000 | -0.0014 | sí |
| mainstream | 0.001 | 0.1944 | 49.2430 | 9.9096 | 10.5952 | -0.0006 | sí |
| mainstream | 0.003 | 0.1940 | 44.8245 | 6.7250 | 22.6025 | 0.0015 | sí |
| mainstream | 0.01 | 0.1928 | 33.6934 | 2.4745 | 45.1792 | 0.0076 | sí |
| mainstream | 0.02 | 0.1914 | 22.2197 | 1.0752 | 60.1378 | 0.0150 | sí |
| mainstream | 0.03 | 0.1903 | 14.3316 | 0.6308 | 68.9218 | 0.0205 | sí |
| mainstream | 0.05 | 0.1885 | 6.7636 | 0.2928 | 78.5479 | 0.0297 | sí |
| mainstream | 0.1 | 0.1862 | 2.3118 | 0.0882 | 88.7000 | 0.0419 | sí |
| mainstream | 0.3 | 0.1827 | 0.7020 | 0.0226 | 96.5512 | 0.0598 | no |
| mainstream | 1 | 0.1807 | 0.2912 | 0.0041 | 98.6008 | 0.0698 | no |
| middle | 0 | 0.2111 | 53.7927 | 14.3811 | 0.0000 | -0.0022 | sí |
| middle | 0.001 | 0.2108 | 50.0063 | 10.1308 | 13.3029 | -0.0006 | sí |
| middle | 0.003 | 0.2103 | 45.2671 | 6.4170 | 26.9323 | 0.0018 | sí |
| middle | 0.01 | 0.2085 | 32.7722 | 2.0394 | 49.5193 | 0.0103 | sí |
| middle | 0.02 | 0.2067 | 20.3832 | 0.8787 | 63.9209 | 0.0186 | sí |
| middle | 0.03 | 0.2055 | 12.7745 | 0.4976 | 71.8705 | 0.0243 | sí |
| middle | 0.05 | 0.2033 | 5.9025 | 0.2262 | 80.6286 | 0.0350 | sí |
| middle | 0.1 | 0.2004 | 2.0563 | 0.0644 | 89.7831 | 0.0486 | sí |
| middle | 0.3 | 0.1968 | 0.6538 | 0.0123 | 96.8699 | 0.0657 | no |
| middle | 1 | 0.1949 | 0.2787 | 0.0000 | 98.7848 | 0.0745 | no |
| niche | 0 | 0.2041 | 57.6294 | 21.4571 | 0.0000 | -0.0003 | sí |
| niche | 0.001 | 0.2038 | 53.2569 | 16.0625 | 14.3523 | 0.0012 | sí |
| niche | 0.003 | 0.2031 | 47.4233 | 11.2072 | 28.5777 | 0.0049 | sí |
| niche | 0.01 | 0.2013 | 34.6719 | 4.3473 | 51.1103 | 0.0135 | sí |
| niche | 0.02 | 0.1996 | 21.8678 | 1.7183 | 64.8926 | 0.0218 | sí |
| niche | 0.03 | 0.1982 | 13.9016 | 0.8657 | 72.5883 | 0.0286 | sí |
| niche | 0.05 | 0.1966 | 6.6157 | 0.3428 | 81.1831 | 0.0365 | sí |
| niche | 0.1 | 0.1942 | 2.2800 | 0.1012 | 90.1899 | 0.0483 | sí |
| niche | 0.3 | 0.1911 | 0.7299 | 0.0179 | 96.7973 | 0.0635 | no |
| niche | 1 | 0.1895 | 0.3145 | 0.0000 | 98.6682 | 0.0713 | no |

## Comparaciones pareadas del punto elegido

Diferencia elegido − referencia, IC bootstrap por usuario. Mide variación entre usuarios, no entre semillas ni entrenamientos. Las diferencias de medianas son mediana(B) − mediana(A); |Δ| y Δ en pp.

### Frente a la base del mismo pool (λ=0): efecto del re-ranking

| modelo | λ | ámbito | medida | diferencia | IC bajo | IC alto | usuarios |
|---|---|---|---|---|---|---|---|
| SAC_Bias | 0.1 | all | ndcg | -0.0097 | -0.0100 | -0.0094 | 115779 |
| SAC_Bias | 0.1 | all | recall | -0.0063 | -0.0067 | -0.0060 | 115779 |
| SAC_Bias | 0.1 | all | abs_delta_median | -52.3370 | -52.6663 | -52.0223 | 115779 |
| SAC_Bias | 0.1 | all | delta_median | -16.0455 | -16.7988 | -15.3613 | 115779 |
| SAC_Bias | 0.1 | niche | ndcg | -0.0099 | -0.0105 | -0.0093 | 38593 |
| SAC_Bias | 0.1 | niche | abs_delta_median | -55.3494 | -56.0747 | -54.7130 | 38593 |
| SAC_Bias | 0.1 | middle | ndcg | -0.0107 | -0.0112 | -0.0102 | 38593 |
| SAC_Bias | 0.1 | middle | abs_delta_median | -51.7364 | -52.4086 | -51.1293 | 38593 |
| SAC_Bias | 0.1 | mainstream | ndcg | -0.0084 | -0.0089 | -0.0079 | 38593 |
| SAC_Bias | 0.1 | mainstream | abs_delta_median | -50.1843 | -50.7796 | -49.6224 | 38593 |

### Frente a SASRec (SASRec_eval): referencia de calidad, global

| modelo | λ | ámbito | medida | diferencia | IC bajo | IC alto | usuarios |
|---|---|---|---|---|---|---|---|
| SAC_Bias | 0.1 | all | ndcg | -0.0094 | -0.0100 | -0.0089 | 115779 |
| SAC_Bias | 0.1 | all | recall | -0.0063 | -0.0068 | -0.0058 | 115779 |
| SAC_Bias | 0.1 | all | abs_delta_median | -52.5554 | -52.9021 | -52.2251 | 115779 |
| SAC_Bias | 0.1 | all | delta_median | -12.7902 | -13.4666 | -12.1507 | 115779 |

`reranking_frontier_paired.csv` incluye todas las medidas, regiones y grupos.

## Calidad por región de ítems (λ=0 y λ elegido)

Head/middle/tail son regiones de ítems por masa de reproducciones de train; se usan para leer calidad observada, no como cuotas ni objetivo.

| modelo | λ | región | nDCG@10 ↑ | Recall micro@10 ↑ | usuarios con relevantes |
|---|---|---|---|---|---|
| SAC_Bias | 0 | head | 0.1224 | 0.0480 | 105208 |
| SAC_Bias | 0 | middle | 0.0912 | 0.0366 | 99314 |
| SAC_Bias | 0 | tail | 0.0661 | 0.0175 | 89638 |
| SAC_Bias | 0.1 | head | 0.1141 | 0.0419 | 105208 |
| SAC_Bias | 0.1 | middle | 0.0911 | 0.0363 | 99314 |
| SAC_Bias | 0.1 | tail | 0.0629 | 0.0155 | 89638 |

## Pool, costo y casos límite

| modelo | N | usuarios | generación de candidatos (s) | re-ranking, toda la grilla (s) | ms por usuario (λ>0) | dispositivo |
|---|---|---|---|---|---|---|
| SAC_Bias | 100 | 115779 | 112.2559 | 606.4770 | 0.5776 | cpu |

Perfiles con mediana de historial inválida (conservan la base, Δ indefinido): SAC_Bias 0.

## Alcance

- La optimalidad cubre el objetivo aditivo dentro del pool declarado; no es optimalidad de nDCG ni del catálogo.
- Una semilla por modelo base; los intervalos bootstrap no sustituyen réplicas de entrenamiento (F15).
- La mediana de la lista puede coincidir con la del historial aun con extremos distintos; |Δ_u| resume solo ese desajuste central.
- El re-ranking es un control de selección de lista, no RL ni la intervención central (SQN-Bias).

## Artefactos

`reports/reranking_frontier_{points,scopes,quality,paired,selection}.csv`, `reports/reranking_frontier.json` (hashes de checkpoints, candidatos, referencia, configuración y cohorte) y la figura. Listas, métricas por usuario y detalles del optimizador permanecen en `data/processed/runs/rerank_frontier/val`.
