# Frontera calidad–desajuste del re-ranking por mediana (F12.2)

Generado por `python -m src.report.reranking_frontier` a partir de las corridas de `python -m src.rerank.run --config reports/f120/rerank.yaml`. Solo validation: 115,779 usuarios, catálogo completo menos lo escuchado antes del corte, Top-10. Popularidad, perfiles, grupos y quintiles se calculan solo con train. Test no se leyó.

## Diseño fijado antes de los resultados

- Objetivo por usuario, exacto dentro del pool: suma q − λ·|mediana(P(lista)) − m_u| / m_u. q es el softmax de los logits supervisados **condicional al pool Top-100**; no es una probabilidad calibrada. Las listas no pueden incluir ítems fuera del pool.
- Grilla fija en la configuración: λ ∈ {0, 0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.3, 1}. λ=0 reproduce la base canónica del pool (verificado al correr). Como q depende de cada modelo, un mismo λ no tiene el mismo efecto en SASRec y SQN.
- Calidad competitiva (ADR-010): caída relativa de nDCG@10 ≤ 5% frente a SASRec (SASRec_eval), global y en niche, middle y mainstream. Es un criterio práctico, no una prueba de no inferioridad.
- Selección por modelo: entre los λ que cumplen las cuatro restricciones, menor mediana global de |Δ_u|; en empate, mayor nDCG global y luego menor λ. Si ningún λ cumple, se declara y no se relaja el umbral.

## Selección

| modelo | λ elegido | λ que cumplen | en el borde superior | Mediana \|Δ\| (%) ↓ | nDCG@10 ↑ | Caída relativa global |
|---|---|---|---|---|---|---|
| SQN_gamma0 | 0.1 | 8 | no | 2.1966 | 0.1943 | 0.0429 |
| SQN_gamma05 | 0.1 | 8 | no | 2.2035 | 0.1955 | 0.0370 |

- **SQN_gamma0:** λ=0.1 cumple las cuatro restricciones con la menor mediana global de |Δ_u| entre 8 λ admisibles.
- **SQN_gamma05:** λ=0.1 cumple las cuatro restricciones con la menor mediana global de |Δ_u| entre 8 λ admisibles.

![Frontera](figures/reranking_frontier.png)

Cada curva recorre la grilla de λ de un modelo. La estrella es la referencia de calidad; la línea punteada, el umbral de caída relativa; el anillo, el λ elegido.

## Frontera global

### SQN_gamma0 + re-ranking

| λ | nDCG@10 ↑ | Recall@10 ↑ | Mediana \|Δ\| (%) ↓ | Mediana Δ (%) [ref. 0] | p25 Δ (%) | p75 Δ (%) | % listas cambiadas | Ítems reemplazados (media) | Caída relativa global | Cumple las 4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.2043 | 0.0995 | 55.2767 | 14.5009 | -35.0187 | 102.3703 | 0.0000 | 0.0000 | -0.0064 | sí |
| 0.001 | 0.2040 | 0.0994 | 51.2351 | 10.3743 | -32.1819 | 92.1745 | 12.8711 | 0.1836 | -0.0050 | sí |
| 0.003 | 0.2035 | 0.0992 | 46.2515 | 6.4901 | -28.3989 | 79.8983 | 26.0324 | 0.4070 | -0.0022 | sí |
| 0.01 | 0.2016 | 0.0981 | 34.1112 | 2.1880 | -20.1422 | 53.6700 | 48.3404 | 0.8881 | 0.0068 | sí |
| 0.02 | 0.2000 | 0.0971 | 21.8124 | 0.9336 | -12.4286 | 32.4901 | 62.7229 | 1.3201 | 0.0150 | sí |
| 0.03 | 0.1987 | 0.0963 | 13.7683 | 0.5194 | -8.1011 | 19.8576 | 70.8298 | 1.6276 | 0.0210 | sí |
| 0.05 | 0.1970 | 0.0950 | 6.2748 | 0.2255 | -4.1911 | 8.4983 | 80.0050 | 2.0513 | 0.0296 | sí |
| 0.1 | 0.1943 | 0.0931 | 2.1966 | 0.0645 | -1.8308 | 2.5712 | 89.5033 | 2.6100 | 0.0429 | sí |
| 0.3 | 0.1910 | 0.0903 | 0.6832 | 0.0120 | -0.6370 | 0.7281 | 96.8293 | 3.1665 | 0.0593 | no |
| 1 | 0.1892 | 0.0889 | 0.2971 | 0.0000 | -0.2951 | 0.2990 | 98.7459 | 3.3889 | 0.0680 | no |

### SQN_gamma05 + re-ranking

| λ | nDCG@10 ↑ | Recall@10 ↑ | Mediana \|Δ\| (%) ↓ | Mediana Δ (%) [ref. 0] | p25 Δ (%) | p75 Δ (%) | % listas cambiadas | Ítems reemplazados (media) | Caída relativa global | Cumple las 4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.2053 | 0.0997 | 57.0901 | 20.6229 | -32.1111 | 115.3483 | 0.0000 | 0.0000 | -0.0111 | sí |
| 0.001 | 0.2050 | 0.0995 | 53.1989 | 16.0698 | -29.2987 | 104.1470 | 12.7856 | 0.1726 | -0.0098 | sí |
| 0.003 | 0.2045 | 0.0993 | 47.9970 | 10.9469 | -25.6872 | 89.9453 | 26.4582 | 0.3943 | -0.0074 | sí |
| 0.01 | 0.2030 | 0.0985 | 35.4272 | 4.2526 | -17.4977 | 60.2660 | 49.3129 | 0.8883 | 0.0001 | sí |
| 0.02 | 0.2014 | 0.0975 | 22.5017 | 1.6483 | -10.5658 | 36.2021 | 63.8112 | 1.3389 | 0.0081 | sí |
| 0.03 | 0.2000 | 0.0966 | 13.9737 | 0.8796 | -6.8378 | 22.4367 | 71.7108 | 1.6539 | 0.0148 | sí |
| 0.05 | 0.1982 | 0.0953 | 6.4651 | 0.3886 | -3.6708 | 9.5041 | 80.5396 | 2.0826 | 0.0237 | sí |
| 0.1 | 0.1955 | 0.0934 | 2.2035 | 0.1227 | -1.6151 | 2.8537 | 89.8911 | 2.6377 | 0.0370 | sí |
| 0.3 | 0.1920 | 0.0905 | 0.6964 | 0.0245 | -0.6133 | 0.7827 | 96.9079 | 3.1781 | 0.0540 | no |
| 1 | 0.1903 | 0.0892 | 0.3030 | 0.0067 | -0.2804 | 0.3261 | 98.7856 | 3.3914 | 0.0625 | no |

Referencia SASRec (SASRec_eval): all nDCG 0.2030, mediana |Δ| 54.7699%; niche nDCG 0.2041, mediana |Δ| 56.5136%; middle nDCG 0.2106, mediana |Δ| 54.9795%; mainstream nDCG 0.1943, mediana |Δ| 53.0196%.

## Por grupo de usuario

Mismos λ en cada grupo; la caída relativa se mide contra SASRec del mismo grupo. Grupo × quintil de historial está en `reranking_frontier_scopes.csv`.

### SQN_gamma0 + re-ranking

| grupo | λ | nDCG@10 ↑ | Mediana \|Δ\| (%) ↓ | Mediana Δ (%) [ref. 0] | % listas cambiadas | Caída relativa | Cumple |
|---|---|---|---|---|---|---|---|
| mainstream | 0 | 0.1950 | 53.2566 | 15.1319 | 0.0000 | -0.0034 | sí |
| mainstream | 0.001 | 0.1948 | 49.8745 | 11.4533 | 10.7714 | -0.0026 | sí |
| mainstream | 0.003 | 0.1945 | 45.3538 | 8.0445 | 22.8876 | -0.0008 | sí |
| mainstream | 0.01 | 0.1933 | 34.4473 | 3.1224 | 45.2388 | 0.0054 | sí |
| mainstream | 0.02 | 0.1919 | 22.6722 | 1.3603 | 60.4773 | 0.0122 | sí |
| mainstream | 0.03 | 0.1908 | 14.7287 | 0.7911 | 68.8804 | 0.0179 | sí |
| mainstream | 0.05 | 0.1891 | 6.8922 | 0.3390 | 78.5583 | 0.0267 | sí |
| mainstream | 0.1 | 0.1866 | 2.3409 | 0.1029 | 88.7778 | 0.0395 | sí |
| mainstream | 0.3 | 0.1831 | 0.6886 | 0.0193 | 96.6678 | 0.0577 | no |
| mainstream | 1 | 0.1811 | 0.2958 | 0.0026 | 98.6682 | 0.0678 | no |
| middle | 0 | 0.2120 | 55.3182 | 12.5922 | 0.0000 | -0.0066 | sí |
| middle | 0.001 | 0.2117 | 51.1429 | 8.4697 | 13.7667 | -0.0050 | sí |
| middle | 0.003 | 0.2111 | 46.0863 | 4.7572 | 27.0749 | -0.0022 | sí |
| middle | 0.01 | 0.2090 | 33.6686 | 1.5628 | 49.5893 | 0.0078 | sí |
| middle | 0.02 | 0.2071 | 20.9994 | 0.6723 | 63.6955 | 0.0168 | sí |
| middle | 0.03 | 0.2057 | 13.0117 | 0.3868 | 71.8006 | 0.0234 | sí |
| middle | 0.05 | 0.2038 | 5.7226 | 0.1805 | 80.7323 | 0.0325 | sí |
| middle | 0.1 | 0.2008 | 2.0277 | 0.0502 | 89.9878 | 0.0465 | sí |
| middle | 0.3 | 0.1974 | 0.6467 | 0.0073 | 97.0072 | 0.0630 | no |
| middle | 1 | 0.1956 | 0.2856 | 0.0000 | 98.8703 | 0.0714 | no |
| niche | 0 | 0.2059 | 57.4030 | 15.7630 | 0.0000 | -0.0092 | sí |
| niche | 0.001 | 0.2056 | 52.8264 | 11.1748 | 14.0751 | -0.0074 | sí |
| niche | 0.003 | 0.2048 | 47.3129 | 6.7882 | 28.1346 | -0.0035 | sí |
| niche | 0.01 | 0.2026 | 34.1029 | 2.1385 | 50.1930 | 0.0071 | sí |
| niche | 0.02 | 0.2008 | 21.6678 | 0.8511 | 63.9961 | 0.0158 | sí |
| niche | 0.03 | 0.1997 | 13.5446 | 0.4592 | 71.8084 | 0.0215 | sí |
| niche | 0.05 | 0.1981 | 6.1950 | 0.1870 | 80.7245 | 0.0294 | sí |
| niche | 0.1 | 0.1954 | 2.2176 | 0.0482 | 89.7443 | 0.0423 | sí |
| niche | 0.3 | 0.1925 | 0.7185 | 0.0090 | 96.8129 | 0.0568 | no |
| niche | 1 | 0.1909 | 0.3131 | 0.0000 | 98.6992 | 0.0647 | no |

### SQN_gamma05 + re-ranking

| grupo | λ | nDCG@10 ↑ | Mediana \|Δ\| (%) ↓ | Mediana Δ (%) [ref. 0] | % listas cambiadas | Caída relativa | Cumple |
|---|---|---|---|---|---|---|---|
| mainstream | 0 | 0.1954 | 54.5402 | 18.7605 | 0.0000 | -0.0058 | sí |
| mainstream | 0.001 | 0.1953 | 51.2203 | 15.2126 | 10.2817 | -0.0050 | sí |
| mainstream | 0.003 | 0.1951 | 46.7664 | 10.8141 | 22.5119 | -0.0039 | sí |
| mainstream | 0.01 | 0.1940 | 35.1633 | 4.6955 | 45.4953 | 0.0015 | sí |
| mainstream | 0.02 | 0.1927 | 23.1014 | 1.9361 | 60.8141 | 0.0083 | sí |
| mainstream | 0.03 | 0.1915 | 14.7848 | 1.0395 | 69.0307 | 0.0146 | sí |
| mainstream | 0.05 | 0.1897 | 6.8931 | 0.4688 | 78.8537 | 0.0236 | sí |
| mainstream | 0.1 | 0.1871 | 2.3257 | 0.1429 | 88.9954 | 0.0372 | sí |
| mainstream | 0.3 | 0.1837 | 0.6976 | 0.0244 | 96.6186 | 0.0548 | no |
| mainstream | 1 | 0.1819 | 0.2955 | 0.0048 | 98.7381 | 0.0641 | no |
| middle | 0 | 0.2132 | 56.9862 | 19.2728 | 0.0000 | -0.0122 | sí |
| middle | 0.001 | 0.2129 | 53.0238 | 14.5805 | 13.5672 | -0.0106 | sí |
| middle | 0.003 | 0.2124 | 47.8917 | 9.5255 | 27.7848 | -0.0082 | sí |
| middle | 0.01 | 0.2107 | 35.0783 | 3.4165 | 50.7786 | -0.0001 | sí |
| middle | 0.02 | 0.2088 | 21.6499 | 1.3088 | 64.9315 | 0.0086 | sí |
| middle | 0.03 | 0.2072 | 13.3062 | 0.7262 | 72.8085 | 0.0161 | sí |
| middle | 0.05 | 0.2053 | 6.0742 | 0.3363 | 81.1883 | 0.0256 | sí |
| middle | 0.1 | 0.2022 | 2.0463 | 0.1114 | 90.1770 | 0.0398 | sí |
| middle | 0.3 | 0.1986 | 0.6641 | 0.0208 | 97.1316 | 0.0573 | no |
| middle | 1 | 0.1968 | 0.2936 | 0.0059 | 98.8547 | 0.0657 | no |
| niche | 0 | 0.2072 | 60.4745 | 24.0374 | 0.0000 | -0.0152 | sí |
| niche | 0.001 | 0.2068 | 55.7753 | 18.4312 | 14.5078 | -0.0134 | sí |
| niche | 0.003 | 0.2061 | 49.7052 | 12.6182 | 29.0778 | -0.0100 | sí |
| niche | 0.01 | 0.2043 | 35.9715 | 4.7615 | 51.6648 | -0.0010 | sí |
| niche | 0.02 | 0.2026 | 22.6856 | 1.8044 | 65.6881 | 0.0073 | sí |
| niche | 0.03 | 0.2013 | 13.8795 | 0.8828 | 73.2931 | 0.0136 | sí |
| niche | 0.05 | 0.1996 | 6.3963 | 0.3748 | 81.5770 | 0.0220 | sí |
| niche | 0.1 | 0.1972 | 2.2356 | 0.1210 | 90.5009 | 0.0338 | sí |
| niche | 0.3 | 0.1939 | 0.7294 | 0.0283 | 96.9735 | 0.0500 | no |
| niche | 1 | 0.1923 | 0.3210 | 0.0095 | 98.7640 | 0.0578 | no |

## Comparaciones pareadas del punto elegido

Diferencia elegido − referencia, IC bootstrap por usuario. Mide variación entre usuarios, no entre semillas ni entrenamientos. Las diferencias de medianas son mediana(B) − mediana(A); |Δ| y Δ en pp.

### Frente a la base del mismo pool (λ=0): efecto del re-ranking

| modelo | λ | ámbito | medida | diferencia | IC bajo | IC alto | usuarios |
|---|---|---|---|---|---|---|---|
| SQN_gamma0 | 0.1 | all | ndcg | -0.0100 | -0.0103 | -0.0097 | 115779 |
| SQN_gamma0 | 0.1 | all | recall | -0.0064 | -0.0068 | -0.0061 | 115779 |
| SQN_gamma0 | 0.1 | all | abs_delta_median | -53.0800 | -53.4468 | -52.7387 | 115779 |
| SQN_gamma0 | 0.1 | all | delta_median | -14.4364 | -15.0731 | -13.8181 | 115779 |
| SQN_gamma0 | 0.1 | niche | ndcg | -0.0105 | -0.0111 | -0.0100 | 38593 |
| SQN_gamma0 | 0.1 | niche | abs_delta_median | -55.1854 | -55.8954 | -54.5085 | 38593 |
| SQN_gamma0 | 0.1 | middle | ndcg | -0.0112 | -0.0118 | -0.0107 | 38593 |
| SQN_gamma0 | 0.1 | middle | abs_delta_median | -53.2905 | -53.8611 | -52.6558 | 38593 |
| SQN_gamma0 | 0.1 | mainstream | ndcg | -0.0083 | -0.0088 | -0.0079 | 38593 |
| SQN_gamma0 | 0.1 | mainstream | abs_delta_median | -50.9157 | -51.5922 | -50.2851 | 38593 |
| SQN_gamma05 | 0.1 | all | ndcg | -0.0098 | -0.0101 | -0.0095 | 115779 |
| SQN_gamma05 | 0.1 | all | recall | -0.0063 | -0.0067 | -0.0059 | 115779 |
| SQN_gamma05 | 0.1 | all | abs_delta_median | -54.8866 | -55.2428 | -54.5173 | 115779 |
| SQN_gamma05 | 0.1 | all | delta_median | -20.5002 | -21.1888 | -19.8239 | 115779 |
| SQN_gamma05 | 0.1 | niche | ndcg | -0.0100 | -0.0106 | -0.0094 | 38593 |
| SQN_gamma05 | 0.1 | niche | abs_delta_median | -58.2389 | -59.0309 | -57.4153 | 38593 |
| SQN_gamma05 | 0.1 | middle | ndcg | -0.0110 | -0.0116 | -0.0104 | 38593 |
| SQN_gamma05 | 0.1 | middle | abs_delta_median | -54.9399 | -55.5491 | -54.2602 | 38593 |
| SQN_gamma05 | 0.1 | mainstream | ndcg | -0.0083 | -0.0088 | -0.0079 | 38593 |
| SQN_gamma05 | 0.1 | mainstream | abs_delta_median | -52.2145 | -52.7883 | -51.5654 | 38593 |

### Frente a SASRec (SASRec_eval): referencia de calidad, global

| modelo | λ | ámbito | medida | diferencia | IC bajo | IC alto | usuarios |
|---|---|---|---|---|---|---|---|
| SQN_gamma0 | 0.1 | all | ndcg | -0.0087 | -0.0093 | -0.0081 | 115779 |
| SQN_gamma0 | 0.1 | all | recall | -0.0060 | -0.0065 | -0.0055 | 115779 |
| SQN_gamma0 | 0.1 | all | abs_delta_median | -52.5733 | -52.9156 | -52.2356 | 115779 |
| SQN_gamma0 | 0.1 | all | delta_median | -12.8092 | -13.4792 | -12.1627 | 115779 |
| SQN_gamma05 | 0.1 | all | ndcg | -0.0075 | -0.0080 | -0.0070 | 115779 |
| SQN_gamma05 | 0.1 | all | recall | -0.0056 | -0.0062 | -0.0051 | 115779 |
| SQN_gamma05 | 0.1 | all | abs_delta_median | -52.5664 | -52.9137 | -52.2323 | 115779 |
| SQN_gamma05 | 0.1 | all | delta_median | -12.7510 | -13.4191 | -12.1086 | 115779 |

`reranking_frontier_paired.csv` incluye todas las medidas, regiones y grupos.

## Calidad por región de ítems (λ=0 y λ elegido)

Head/middle/tail son regiones de ítems por masa de reproducciones de train; se usan para leer calidad observada, no como cuotas ni objetivo.

| modelo | λ | región | nDCG@10 ↑ | Recall micro@10 ↑ | usuarios con relevantes |
|---|---|---|---|---|---|
| SQN_gamma0 | 0 | head | 0.1219 | 0.0478 | 105208 |
| SQN_gamma0 | 0 | middle | 0.0913 | 0.0367 | 99314 |
| SQN_gamma0 | 0 | tail | 0.0682 | 0.0181 | 89638 |
| SQN_gamma0 | 0.1 | head | 0.1138 | 0.0417 | 105208 |
| SQN_gamma0 | 0.1 | middle | 0.0911 | 0.0363 | 99314 |
| SQN_gamma0 | 0.1 | tail | 0.0645 | 0.0159 | 89638 |
| SQN_gamma05 | 0 | head | 0.1242 | 0.0487 | 105208 |
| SQN_gamma05 | 0 | middle | 0.0910 | 0.0366 | 99314 |
| SQN_gamma05 | 0 | tail | 0.0673 | 0.0178 | 89638 |
| SQN_gamma05 | 0.1 | head | 0.1155 | 0.0423 | 105208 |
| SQN_gamma05 | 0.1 | middle | 0.0912 | 0.0365 | 99314 |
| SQN_gamma05 | 0.1 | tail | 0.0641 | 0.0157 | 89638 |

## Pool, costo y casos límite

| modelo | N | usuarios | generación de candidatos (s) | re-ranking, toda la grilla (s) | ms por usuario (λ>0) | dispositivo |
|---|---|---|---|---|---|---|
| SQN_gamma0 | 100 | 115779 | 69.0499 | 436.9451 | 0.4161 | cpu |
| SQN_gamma05 | 100 | 115779 | 79.3250 | 511.8883 | 0.4878 | cpu |

Perfiles con mediana de historial inválida (conservan la base, Δ indefinido): SQN_gamma0 0, SQN_gamma05 0.

## Alcance

- La optimalidad cubre el objetivo aditivo dentro del pool declarado; no es optimalidad de nDCG ni del catálogo.
- Una semilla por modelo base; los intervalos bootstrap no sustituyen réplicas de entrenamiento (F15).
- La mediana de la lista puede coincidir con la del historial aun con extremos distintos; |Δ_u| resume solo ese desajuste central.
- El re-ranking es un control de selección de lista, no RL ni la intervención central (SQN-Bias).

## Artefactos

`reports/reranking_frontier_{points,scopes,quality,paired,selection}.csv`, `reports/reranking_frontier.json` (hashes de checkpoints, candidatos, referencia, configuración y cohorte) y la figura. Listas, métricas por usuario y detalles del optimizador permanecen en `data/processed/runs/f120/rerank`.
