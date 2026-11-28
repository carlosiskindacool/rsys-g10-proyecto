# Frontera calidad–desajuste del re-ranking por mediana (F12.2)

Generado por `python -m src.report.reranking_frontier` a partir de las corridas de `python -m src.rerank.run --config config/rerank_frontier.yaml`. Solo validation: 115,779 usuarios, catálogo completo menos lo escuchado antes del corte, Top-10. Popularidad, perfiles, grupos y quintiles se calculan solo con train. Test no se leyó.

## Diseño fijado antes de los resultados

- Objetivo por usuario, exacto dentro del pool: suma q − λ·|mediana(P(lista)) − m_u| / m_u. q es el softmax de los logits supervisados **condicional al pool Top-100**; no es una probabilidad calibrada. Las listas no pueden incluir ítems fuera del pool.
- Grilla fija en la configuración: λ ∈ {0, 0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.3, 1}. λ=0 reproduce la base canónica del pool (verificado al correr). Como q depende de cada modelo, un mismo λ no tiene el mismo efecto en SASRec y SQN.
- Calidad competitiva (ADR-010): caída relativa de nDCG@10 ≤ 5% frente a SASRec (SASRec_eval), global y en niche, middle y mainstream. Es un criterio práctico, no una prueba de no inferioridad.
- Selección por modelo: entre los λ que cumplen las cuatro restricciones, menor mediana global de |Δ_u|; en empate, mayor nDCG global y luego menor λ. Si ningún λ cumple, se declara y no se relaja el umbral.

## Selección

| modelo | λ elegido | λ que cumplen | en el borde superior | Mediana |Δ| (%) ↓ | nDCG@10 ↑ | Caída relativa global |
|---|---|---|---|---|---|---|
| SASRec | 0.05 | 7 | no | 6.2807 | 0.1954 | 0.0376 |
| SQN | 0.1 | 8 | no | 2.1633 | 0.1947 | 0.0409 |

- **SASRec:** λ=0.05 cumple las cuatro restricciones con la menor mediana global de |Δ_u| entre 7 λ admisibles.
- **SQN:** λ=0.1 cumple las cuatro restricciones con la menor mediana global de |Δ_u| entre 8 λ admisibles.

![Frontera](figures/reranking_frontier.png)

Cada curva recorre la grilla de λ de un modelo. La estrella es la referencia de calidad; la línea punteada, el umbral de caída relativa; el anillo, el λ elegido.

## Frontera global

### SASRec + re-ranking

| λ | nDCG@10 ↑ | Recall@10 ↑ | Mediana |Δ| (%) ↓ | Mediana Δ (%) [ref. 0] | p25 Δ (%) | p75 Δ (%) | % listas cambiadas | Ítems reemplazados (media) | Caída relativa global | Cumple las 4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.2030 | 0.0990 | 54.7699 | 12.8737 | -36.2686 | 99.8847 | 0.0000 | 0.0000 | 0.0000 | sí |
| 0.001 | 0.2025 | 0.0988 | 50.2130 | 8.2660 | -32.5375 | 88.3500 | 13.7132 | 0.2158 | 0.0024 | sí |
| 0.003 | 0.2017 | 0.0984 | 45.0470 | 4.7740 | -28.6556 | 76.1337 | 26.6680 | 0.4462 | 0.0064 | sí |
| 0.01 | 0.1998 | 0.0973 | 32.8481 | 1.4680 | -19.9579 | 50.5691 | 48.7541 | 0.9224 | 0.0156 | sí |
| 0.02 | 0.1982 | 0.0963 | 20.7300 | 0.6394 | -12.5377 | 30.2483 | 63.0201 | 1.3454 | 0.0235 | sí |
| 0.03 | 0.1971 | 0.0955 | 13.2124 | 0.3773 | -8.2028 | 18.5617 | 71.1571 | 1.6425 | 0.0291 | sí |
| 0.05 | 0.1954 | 0.0943 | 6.2807 | 0.1740 | -4.3772 | 8.2015 | 80.2011 | 2.0573 | 0.0376 | sí |
| 0.1 | 0.1930 | 0.0925 | 2.1554 | 0.0565 | -1.8026 | 2.5180 | 89.6872 | 2.6070 | 0.0492 | no |
| 0.3 | 0.1899 | 0.0898 | 0.6848 | 0.0123 | -0.6395 | 0.7321 | 96.8025 | 3.1556 | 0.0647 | no |
| 1 | 0.1881 | 0.0884 | 0.2970 | 0.0000 | -0.2920 | 0.3030 | 98.7234 | 3.3730 | 0.0736 | no |

### SQN + re-ranking

| λ | nDCG@10 ↑ | Recall@10 ↑ | Mediana |Δ| (%) ↓ | Mediana Δ (%) [ref. 0] | p25 Δ (%) | p75 Δ (%) | % listas cambiadas | Ítems reemplazados (media) | Caída relativa global | Cumple las 4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.2047 | 0.0998 | 55.6772 | 15.3573 | -35.0020 | 104.3922 | 0.0000 | 0.0000 | -0.0082 | sí |
| 0.001 | 0.2044 | 0.0997 | 51.6277 | 11.0658 | -32.1868 | 93.8598 | 12.7674 | 0.1784 | -0.0069 | sí |
| 0.003 | 0.2038 | 0.0993 | 46.5855 | 7.0881 | -28.6599 | 80.8622 | 25.9607 | 0.3991 | -0.0039 | sí |
| 0.01 | 0.2022 | 0.0985 | 34.3342 | 2.4335 | -20.1578 | 54.4200 | 48.3369 | 0.8786 | 0.0038 | sí |
| 0.02 | 0.2006 | 0.0974 | 21.5667 | 1.0167 | -12.2898 | 32.4957 | 62.9104 | 1.3182 | 0.0121 | sí |
| 0.03 | 0.1992 | 0.0966 | 13.4789 | 0.5692 | -7.9442 | 19.6614 | 71.0872 | 1.6309 | 0.0187 | sí |
| 0.05 | 0.1974 | 0.0953 | 6.2573 | 0.2593 | -4.1082 | 8.4970 | 80.1708 | 2.0499 | 0.0274 | sí |
| 0.1 | 0.1947 | 0.0932 | 2.1633 | 0.0828 | -1.7183 | 2.6099 | 89.6164 | 2.6112 | 0.0409 | sí |
| 0.3 | 0.1913 | 0.0903 | 0.6890 | 0.0166 | -0.6283 | 0.7508 | 96.8587 | 3.1592 | 0.0579 | no |
| 1 | 0.1894 | 0.0890 | 0.2997 | 0.0000 | -0.2894 | 0.3107 | 98.7770 | 3.3786 | 0.0668 | no |

Referencia SASRec (SASRec_eval): all nDCG 0.2030, mediana |Δ| 54.7699%; niche nDCG 0.2041, mediana |Δ| 56.5136%; middle nDCG 0.2106, mediana |Δ| 54.9795%; mainstream nDCG 0.1943, mediana |Δ| 53.0196%.

## Por grupo de usuario

Mismos λ en cada grupo; la caída relativa se mide contra SASRec del mismo grupo. Grupo × quintil de historial está en `reranking_frontier_scopes.csv`.

### SASRec + re-ranking

| grupo | λ | nDCG@10 ↑ | Mediana |Δ| (%) ↓ | Mediana Δ (%) [ref. 0] | % listas cambiadas | Caída relativa | Cumple |
|---|---|---|---|---|---|---|---|
| mainstream | 0 | 0.1943 | 53.0196 | 13.2433 | 0.0000 | 0.0000 | sí |
| mainstream | 0.001 | 0.1941 | 49.2122 | 9.4760 | 11.5332 | 0.0012 | sí |
| mainstream | 0.003 | 0.1935 | 44.6044 | 6.2223 | 23.2063 | 0.0040 | sí |
| mainstream | 0.01 | 0.1921 | 33.3882 | 2.3277 | 45.5393 | 0.0112 | sí |
| mainstream | 0.02 | 0.1910 | 21.7117 | 1.0621 | 60.6224 | 0.0172 | sí |
| mainstream | 0.03 | 0.1900 | 14.1210 | 0.6512 | 69.3986 | 0.0221 | sí |
| mainstream | 0.05 | 0.1883 | 6.8468 | 0.3030 | 79.0947 | 0.0307 | sí |
| mainstream | 0.1 | 0.1859 | 2.2524 | 0.0999 | 88.9643 | 0.0431 | sí |
| mainstream | 0.3 | 0.1825 | 0.6953 | 0.0207 | 96.5590 | 0.0607 | no |
| mainstream | 1 | 0.1806 | 0.2927 | 0.0042 | 98.6578 | 0.0703 | no |
| middle | 0 | 0.2106 | 54.9795 | 11.8554 | 0.0000 | 0.0000 | sí |
| middle | 0.001 | 0.2101 | 50.4042 | 7.0221 | 14.5622 | 0.0024 | sí |
| middle | 0.003 | 0.2093 | 45.0397 | 3.4947 | 28.0543 | 0.0066 | sí |
| middle | 0.01 | 0.2071 | 32.3197 | 0.9827 | 50.5325 | 0.0170 | sí |
| middle | 0.02 | 0.2051 | 20.0138 | 0.4624 | 64.5376 | 0.0261 | sí |
| middle | 0.03 | 0.2038 | 12.4592 | 0.2817 | 72.2022 | 0.0324 | sí |
| middle | 0.05 | 0.2020 | 5.7478 | 0.1323 | 81.0043 | 0.0412 | sí |
| middle | 0.1 | 0.1994 | 1.9851 | 0.0480 | 90.1666 | 0.0535 | no |
| middle | 0.3 | 0.1961 | 0.6477 | 0.0113 | 96.9476 | 0.0689 | no |
| middle | 1 | 0.1943 | 0.2849 | 0.0000 | 98.7511 | 0.0776 | no |
| niche | 0 | 0.2041 | 56.5136 | 13.7528 | 0.0000 | 0.0000 | sí |
| niche | 0.001 | 0.2033 | 51.0334 | 8.3857 | 15.0442 | 0.0037 | sí |
| niche | 0.003 | 0.2023 | 45.5245 | 4.6572 | 28.7436 | 0.0085 | sí |
| niche | 0.01 | 0.2003 | 32.7818 | 1.3943 | 50.1904 | 0.0183 | sí |
| niche | 0.02 | 0.1986 | 20.4351 | 0.5326 | 63.9002 | 0.0267 | sí |
| niche | 0.03 | 0.1975 | 13.0398 | 0.2940 | 71.8705 | 0.0322 | sí |
| niche | 0.05 | 0.1958 | 6.2648 | 0.1188 | 80.5042 | 0.0403 | sí |
| niche | 0.1 | 0.1938 | 2.2273 | 0.0354 | 89.9308 | 0.0504 | no |
| niche | 0.3 | 0.1910 | 0.7120 | 0.0083 | 96.9010 | 0.0641 | no |
| niche | 1 | 0.1892 | 0.3136 | 0.0000 | 98.7614 | 0.0727 | no |

### SQN + re-ranking

| grupo | λ | nDCG@10 ↑ | Mediana |Δ| (%) ↓ | Mediana Δ (%) [ref. 0] | % listas cambiadas | Caída relativa | Cumple |
|---|---|---|---|---|---|---|---|
| mainstream | 0 | 0.1952 | 53.4191 | 15.3457 | 0.0000 | -0.0048 | sí |
| mainstream | 0.001 | 0.1951 | 50.0901 | 11.9407 | 10.4630 | -0.0041 | sí |
| mainstream | 0.003 | 0.1947 | 45.6690 | 8.0484 | 22.7684 | -0.0020 | sí |
| mainstream | 0.01 | 0.1936 | 34.4133 | 3.1080 | 45.0108 | 0.0038 | sí |
| mainstream | 0.02 | 0.1923 | 22.6627 | 1.3622 | 60.3037 | 0.0101 | sí |
| mainstream | 0.03 | 0.1911 | 14.6679 | 0.7916 | 68.9996 | 0.0163 | sí |
| mainstream | 0.05 | 0.1894 | 6.7786 | 0.3525 | 78.7423 | 0.0254 | sí |
| mainstream | 0.1 | 0.1868 | 2.3128 | 0.1222 | 88.7700 | 0.0387 | sí |
| mainstream | 0.3 | 0.1832 | 0.6963 | 0.0170 | 96.5771 | 0.0571 | no |
| mainstream | 1 | 0.1812 | 0.2979 | 0.0000 | 98.6785 | 0.0674 | no |
| middle | 0 | 0.2126 | 55.7957 | 13.8646 | 0.0000 | -0.0094 | sí |
| middle | 0.001 | 0.2123 | 51.6873 | 9.1060 | 13.4791 | -0.0078 | sí |
| middle | 0.003 | 0.2117 | 46.5740 | 5.5531 | 26.9634 | -0.0050 | sí |
| middle | 0.01 | 0.2099 | 34.1898 | 1.7608 | 49.6334 | 0.0034 | sí |
| middle | 0.02 | 0.2079 | 20.9294 | 0.7606 | 64.0297 | 0.0129 | sí |
| middle | 0.03 | 0.2064 | 12.7936 | 0.4320 | 72.0467 | 0.0200 | sí |
| middle | 0.05 | 0.2046 | 5.7746 | 0.1720 | 80.9318 | 0.0289 | sí |
| middle | 0.1 | 0.2015 | 1.9789 | 0.0554 | 90.0267 | 0.0434 | sí |
| middle | 0.3 | 0.1979 | 0.6530 | 0.0127 | 97.1186 | 0.0603 | no |
| middle | 1 | 0.1961 | 0.2865 | 0.0051 | 98.8677 | 0.0689 | no |
| niche | 0 | 0.2061 | 57.7959 | 16.8627 | 0.0000 | -0.0101 | sí |
| niche | 0.001 | 0.2058 | 53.1611 | 11.9898 | 14.3601 | -0.0087 | sí |
| niche | 0.003 | 0.2050 | 47.5265 | 7.6275 | 28.1502 | -0.0045 | sí |
| niche | 0.01 | 0.2032 | 34.3943 | 2.6092 | 50.3666 | 0.0043 | sí |
| niche | 0.02 | 0.2014 | 21.1660 | 0.9908 | 64.3977 | 0.0131 | sí |
| niche | 0.03 | 0.2001 | 13.0910 | 0.5442 | 72.2152 | 0.0196 | sí |
| niche | 0.05 | 0.1984 | 6.2127 | 0.2747 | 80.8385 | 0.0279 | sí |
| niche | 0.1 | 0.1959 | 2.1972 | 0.0853 | 90.0526 | 0.0402 | sí |
| niche | 0.3 | 0.1926 | 0.7188 | 0.0201 | 96.8803 | 0.0563 | no |
| niche | 1 | 0.1910 | 0.3158 | 0.0077 | 98.7848 | 0.0641 | no |

## Comparaciones pareadas del punto elegido

Diferencia elegido − referencia, IC bootstrap por usuario. Mide variación entre usuarios, no entre semillas ni entrenamientos. Las diferencias de medianas son mediana(B) − mediana(A); |Δ| y Δ en pp.

### Frente a la base del mismo pool (λ=0): efecto del re-ranking

| modelo | λ | ámbito | medida | diferencia | IC bajo | IC alto | usuarios |
|---|---|---|---|---|---|---|---|
| SASRec | 0.05 | all | ndcg | -0.0076 | -0.0079 | -0.0074 | 115779 |
| SASRec | 0.05 | all | recall | -0.0048 | -0.0051 | -0.0044 | 115779 |
| SASRec | 0.05 | all | abs_delta_median | -48.4892 | -48.8357 | -48.1456 | 115779 |
| SASRec | 0.05 | all | delta_median | -12.6996 | -13.3612 | -12.0616 | 115779 |
| SASRec | 0.05 | niche | ndcg | -0.0082 | -0.0087 | -0.0077 | 38593 |
| SASRec | 0.05 | niche | abs_delta_median | -50.2488 | -51.0077 | -49.5830 | 38593 |
| SASRec | 0.05 | middle | ndcg | -0.0087 | -0.0092 | -0.0082 | 38593 |
| SASRec | 0.05 | middle | abs_delta_median | -49.2317 | -49.8053 | -48.6799 | 38593 |
| SASRec | 0.05 | mainstream | ndcg | -0.0060 | -0.0064 | -0.0056 | 38593 |
| SASRec | 0.05 | mainstream | abs_delta_median | -46.1729 | -46.8330 | -45.6095 | 38593 |
| SQN | 0.1 | all | ndcg | -0.0100 | -0.0102 | -0.0097 | 115779 |
| SQN | 0.1 | all | recall | -0.0066 | -0.0069 | -0.0062 | 115779 |
| SQN | 0.1 | all | abs_delta_median | -53.5139 | -53.8384 | -53.1383 | 115779 |
| SQN | 0.1 | all | delta_median | -15.2745 | -15.8738 | -14.5545 | 115779 |
| SQN | 0.1 | niche | ndcg | -0.0103 | -0.0109 | -0.0098 | 38593 |
| SQN | 0.1 | niche | abs_delta_median | -55.5986 | -56.4487 | -54.9563 | 38593 |
| SQN | 0.1 | middle | ndcg | -0.0111 | -0.0116 | -0.0106 | 38593 |
| SQN | 0.1 | middle | abs_delta_median | -53.8168 | -54.4184 | -53.1755 | 38593 |
| SQN | 0.1 | mainstream | ndcg | -0.0084 | -0.0089 | -0.0080 | 38593 |
| SQN | 0.1 | mainstream | abs_delta_median | -51.1063 | -51.7802 | -50.4835 | 38593 |

### Frente a SASRec (SASRec_eval): referencia de calidad, global

| modelo | λ | ámbito | medida | diferencia | IC bajo | IC alto | usuarios |
|---|---|---|---|---|---|---|---|
| SASRec | 0.05 | all | ndcg | -0.0076 | -0.0079 | -0.0074 | 115779 |
| SASRec | 0.05 | all | recall | -0.0048 | -0.0051 | -0.0044 | 115779 |
| SASRec | 0.05 | all | abs_delta_median | -48.4892 | -48.8357 | -48.1456 | 115779 |
| SASRec | 0.05 | all | delta_median | -12.6996 | -13.3612 | -12.0616 | 115779 |
| SQN | 0.1 | all | ndcg | -0.0083 | -0.0089 | -0.0078 | 115779 |
| SQN | 0.1 | all | recall | -0.0058 | -0.0064 | -0.0053 | 115779 |
| SQN | 0.1 | all | abs_delta_median | -52.6066 | -52.9514 | -52.2722 | 115779 |
| SQN | 0.1 | all | delta_median | -12.7909 | -13.4523 | -12.1477 | 115779 |

`reranking_frontier_paired.csv` incluye todas las medidas, regiones y grupos.

## Calidad por región de ítems (λ=0 y λ elegido)

Head/middle/tail son regiones de ítems por masa de reproducciones de train; se usan para leer calidad observada, no como cuotas ni objetivo.

| modelo | λ | región | nDCG@10 ↑ | Recall micro@10 ↑ | usuarios con relevantes |
|---|---|---|---|---|---|
| SASRec | 0 | head | 0.1215 | 0.0476 | 105208 |
| SASRec | 0 | middle | 0.0902 | 0.0362 | 99314 |
| SASRec | 0 | tail | 0.0679 | 0.0179 | 89638 |
| SASRec | 0.05 | head | 0.1150 | 0.0427 | 105208 |
| SASRec | 0.05 | middle | 0.0902 | 0.0360 | 99314 |
| SASRec | 0.05 | tail | 0.0652 | 0.0163 | 89638 |
| SQN | 0 | head | 0.1224 | 0.0480 | 105208 |
| SQN | 0 | middle | 0.0912 | 0.0366 | 99314 |
| SQN | 0 | tail | 0.0683 | 0.0182 | 89638 |
| SQN | 0.1 | head | 0.1142 | 0.0419 | 105208 |
| SQN | 0.1 | middle | 0.0911 | 0.0363 | 99314 |
| SQN | 0.1 | tail | 0.0647 | 0.0159 | 89638 |

## Pool, costo y casos límite

| modelo | N | usuarios | generación de candidatos (s) | re-ranking, toda la grilla (s) | ms por usuario (λ>0) | dispositivo |
|---|---|---|---|---|---|---|
| SASRec | 100 | 115779 | 69.4374 | 442.9130 | 0.4216 | cpu |
| SQN | 100 | 115779 | 79.2058 | 453.6664 | 0.4315 | cpu |

Perfiles con mediana de historial inválida (conservan la base, Δ indefinido): SASRec 0, SQN 0.
La base del pool SASRec (λ=0) y la lista original SASRec (SASRec_eval) difieren en el conjunto Top-10 para 1 de 115,779 usuarios (desempate determinista del pool).

## Alcance

- La optimalidad cubre el objetivo aditivo dentro del pool declarado; no es optimalidad de nDCG ni del catálogo.
- Una semilla por modelo base; los intervalos bootstrap no sustituyen réplicas de entrenamiento (F15).
- La mediana de la lista puede coincidir con la del historial aun con extremos distintos; |Δ_u| resume solo ese desajuste central.
- El re-ranking es un control de selección de lista, no RL ni la intervención central (SQN-Bias).

## Artefactos

`reports/reranking_frontier_{points,scopes,quality,paired,selection}.csv`, `reports/reranking_frontier.json` (hashes de checkpoints, candidatos, referencia, configuración y cohorte) y la figura. Listas, métricas por usuario y detalles del optimizador permanecen en `data/processed/runs/rerank_frontier/val`.
