# SAC frente a SQN con la recompensa recortada · #125

Generado por `python -m src.report.sac_comparison`. Validación temporal, Top-10, semilla 42. Test no se usó para elegir nada.

## Configuración

SAC-Bias sigue a Xin et al. (2020), sección 3.2, con T = 384 actualizaciones de SQN antes de ponderar el actor por Q, el T elegido en el piloto B. Comparte con SQN-Bias los datos, la muestra de usuarios, la arquitectura, la recompensa recortada al 15 % (ADR-016), γ, el presupuesto máximo y la regla de selección. El script lo verifica antes de evaluar. Solo cambian las filas marcadas como mecanismo.

| parámetro | SQN-Bias | SAC-Bias | SAC-B | rol |
|---|---|---|---|---|
| loss | sqn_next_item_cross_entropy+td | xin_sac_raw_q_weighted_ce+td | xin_sac_raw_q_weighted_ce+td | mecanismo |
| training_mode | — | xin_sac | xin_sac | mecanismo |
| warmup_updates | — | 384 | 384 | mecanismo |
| q_weight_mode | — | raw | raw | mecanismo |
| negative_q | — | allow | allow | mecanismo |
| td_weight | — | 1.0 | 1.0 | mecanismo |
| selection_start_update | — | 385 | 385 | mecanismo |
| inference_head | — | supervised_a | supervised_a | mecanismo |
| optimizer | adam | adam | adam | fijo |
| lr | 0.001 | 0.001 | 0.001 | fijo |
| batch_size | 512 | 512 | 512 | fijo |
| max_epochs | 20 | 20 | 20 | fijo |
| patience | 6 | 6 | 6 | fijo |
| eval_every | 1 | 1 | 1 | fijo |
| seed | 42 | 42 | 42 | fijo |
| n_train_users | 10000 | 10000 | 10000 | fijo |
| n_val_users | 5000 | 5000 | 5000 | fijo |
| limit | — | — | — | fijo |
| train_users_md5 | 1f3417c436b0bc0dd32dc35e66eaed8e | 1f3417c436b0bc0dd32dc35e66eaed8e | 1f3417c436b0bc0dd32dc35e66eaed8e | fijo |
| gamma | 0.5 | 0.5 | 0.5 | fijo |
| target_every | 1000 | 1000 | 1000 | fijo |
| double_q | swap | swap | swap | fijo |
| reward | relative_clipped α=0.328683 | relative_clipped α=0.328683 | B=(1,2) | fijo |

SAC-Bias corrió 19 épocas en 8.92 horas (macOS-15.7.3-arm64-arm-64bit, mps) y paró por paciencia. El checkpoint es el de la época 13, con 88,543 actualizaciones, 88,159 de ellas con el actor ponderado. SQN-Bias corrió 20 épocas en 5.53 horas en otro equipo, así que el tiempo no compara costos de los métodos.

## Sin re-ranking

SAC-Bias, SASRec y SQN-B se reevaluaron desde sus listas en este equipo. SQN-Bias, SAC-B y WeightedCE vienen de sus reportes versionados (columna `source`), sin intervalos pareados frente a SAC-Bias. Recargar el checkpoint reproduce el nDCG de selección (0.204879).

| model | usuarios | nDCG@10 ↑ | Recall@10 ↑ | Mediana abs Δ (%) ↓ | Mediana Δ (%) [objetivo 0] | source |
|---|---|---|---|---|---|---|
| SASRec | 115779 | 0.2030 | 0.0990 | 54.7686 | 12.8737 | listas locales |
| SQN-B | 115779 | 0.2047 | 0.0998 | 55.6772 | 15.3573 | listas locales |
| SAC-Bias | 115779 | 0.2033 | 0.0991 | 54.5502 | 16.1290 | listas locales |
| SQN-Bias | 115779 | 0.2053 | 0.0997 | 57.0901 | 20.6229 | reports/f54_full/metrics.csv |
| SAC-B | 115779 | 0.2036 | 0.0993 | 56.4495 | 18.3664 | reports/sac_b_full_comparison_scopes.csv |
| WeightedCE | 115779 | 0.2027 | 0.0987 | 52.6443 | 11.5208 | reports/f121/metrics.csv |

Las listas de SASRec y SQN-B se regeneraron en este equipo desde sus checkpoints. Diferencia con las cifras versionadas en `reports/f121/metrics.csv`:

| modelo | métrica | versionado | regenerado | diferencia |
|---|---|---|---|---|
| SASRec | nDCG@10 | 0.2030 | 0.2030 | 0.0000 |
| SASRec | Median abs %ΔMedian | 54.7699 | 54.7686 | -0.0013 |
| SASRec | Median %ΔMedian | 12.8737 | 12.8737 | 0.0000 |
| SQN-B | nDCG@10 | 0.2047 | 0.2047 | 0.0000 |
| SQN-B | Median abs %ΔMedian | 55.6772 | 55.6772 | 0.0000 |
| SQN-B | Median %ΔMedian | 15.3573 | 15.3573 | 0.0000 |

### Frente a SASRec, por grupo

| grupo | Δ nDCG relativo (%) | Δ desajuste (pp) | IC95% inf. | IC95% sup. | cumple tolerancia 5% |
|---|---|---|---|---|---|
| all | 0.1329 | -0.2184 | -0.5139 | 0.1000 | True |
| niche | 0.0302 | 1.1158 | 0.5331 | 1.7021 | True |
| middle | 0.2213 | -1.1868 | -1.7111 | -0.6630 | True |
| mainstream | 0.1449 | -0.5126 | -1.0807 | -0.0018 | True |

Las diferencias de desajuste son puntos porcentuales de la mediana de |Δ_u|; negativas son listas más cercanas al historial. Intervalos pareados por usuario (bootstrap), condicionados a una semilla.

### Frente a SQN-B, global

| metric | estimate | lo | hi | eligible_users |
|---|---|---|---|---|
| ndcg | -0.0014 | -0.0018 | -0.0009 | 115779 |
| abs_delta_median | -1.1270 | -1.3933 | -0.8132 | 115779 |

### Por grupo, todos los modelos

| scope | model | nDCG@10 ↑ | Mediana abs Δ (%) ↓ | Mediana Δ (%) [objetivo 0] |
|---|---|---|---|---|
| mainstream | SAC-B | 0.1954 | 54.4022 | 19.0114 |
| mainstream | SAC-Bias | 0.1946 | 52.4961 | 13.1825 |
| mainstream | SASRec | 0.1943 | 53.0087 | 13.2433 |
| mainstream | SQN-B | 0.1952 | 53.4191 | 15.3457 |
| mainstream | SQN-Bias | 0.1954 | 54.5402 | 18.7605 |
| mainstream | WeightedCE | 0.1943 | 51.3662 | 10.4905 |
| middle | SAC-B | 0.2112 | 56.2109 | 16.7946 |
| middle | SAC-Bias | 0.2111 | 53.7927 | 14.3811 |
| middle | SASRec | 0.2106 | 54.9795 | 11.8554 |
| middle | SQN-B | 0.2126 | 55.7957 | 13.8646 |
| middle | SQN-Bias | 0.2132 | 56.9862 | 19.2728 |
| middle | WeightedCE | 0.2100 | 52.0938 | 9.8621 |
| niche | SAC-B | 0.2041 | 58.9923 | 19.2715 |
| niche | SAC-Bias | 0.2041 | 57.6294 | 21.4571 |
| niche | SASRec | 0.2041 | 56.5136 | 13.7528 |
| niche | SQN-B | 0.2061 | 57.7959 | 16.8627 |
| niche | SQN-Bias | 0.2072 | 60.4745 | 24.0374 |
| niche | WeightedCE | 0.2038 | 55.0704 | 14.1703 |

## Con el mismo re-ranking

Re-ranking por mediana de #123 sobre el Top-100 de cada modelo, con la misma grilla de λ, la misma tolerancia frente a SASRec y la regla de selección de ADR-010 ([frontera de SAC-Bias](sac_comparison/reranking.md)). SQN-Bias no tiene frontera porque su checkpoint no está en este equipo.

| model | lambda | λ que cumplen | sin re-ranking: mediana abs Δ (%) | con re-ranking: mediana abs Δ (%) | con re-ranking: nDCG@10 | caída nDCG global (fracción) |
|---|---|---|---|---|---|---|
| SASRec | 0.0500 | 7 | 54.7686 | 6.2807 | 0.1954 | 0.0376 |
| SQN-B | 0.1000 | 8 | 55.6772 | 2.1633 | 0.1947 | 0.0409 |
| WeightedCE | 0.0500 | 7 | 52.6443 | 6.3533 | 0.1951 | 0.0389 |
| SAC-Bias | 0.1000 | 8 | 54.5502 | 2.2132 | 0.1936 | 0.0464 |

## Estabilidad y costo

Valores no finitos en la telemetría: 0. Distribución de Q, pesos, pérdidas y gradientes sobre 5,177 registros:

| señal | mínimo | p01 | mediana | p99 | máximo |
|---|---|---|---|---|---|
| q_sa_mean | 0.0063 | 2.2555 | 2.5828 | 2.7039 | 2.7275 |
| q_sa_p99 | 0.4145 | 3.5216 | 4.0400 | 4.2887 | 4.4330 |
| q_negative_fraction | 0.0000 | 0.0003 | 0.0012 | 0.0134 | 0.4866 |
| weight_negative_fraction | 0.0000 | 0.0003 | 0.0012 | 0.0104 | 0.0591 |
| weight_min | -3.1018 | -2.3230 | -1.0979 | -0.2821 | 1.0000 |
| weight_max | 1.0000 | 4.2869 | 5.4459 | 6.5698 | 7.2412 |
| L_CE | 5.4032 | 5.4958 | 5.7139 | 9.2607 | 10.9200 |
| L_actor | 10.1885 | 14.0367 | 14.4993 | 18.5889 | 20.6678 |
| L_TD | 0.5067 | 0.5301 | 0.6216 | 1.0268 | 2.9464 |
| grad_total | 1.1702 | 1.6933 | 1.9537 | 3.5532 | 3.6374 |

![Entrenamiento de SAC-Bias](sac_comparison/figures/sac_training.png)

[Promedios por época](sac_comparison/monitor_by_epoch.csv) · [Épocas](sac_comparison/epochs.csv)

## Decisión

Regla aplicada, a partir del criterio de cierre de #125 y de ADR-010. Se escribió después de ver las cifras de validación, así que es una propuesta para el equipo. SAC pasa a la comparación central solo si cumple el criterio de calidad, baja la mediana de |Δ_u| frente a SASRec con un intervalo pareado que excluye cero y además queda bajo los dos controles entrenados con la misma recompensa (SQN-Bias y WeightedCE).

- Cumple el criterio de calidad global y por grupo: sí.
- Baja el desajuste frente a SASRec con IC excluyendo cero: no (-0.22 pp, IC [-0.51, 0.10]).
- Queda bajo SQN-Bias (57.09) y WeightedCE (52.64): no (SAC-Bias: 54.55).

**SAC-Bias no pasa a la comparación central.** Se registra la evidencia y no se abre un barrido adicional de T, semillas ni recompensas. Como SAC no se adopta como método principal, no corresponde la comparación γ = 0 frente a 0,5 dentro de SAC.

## Límites

- Una semilla por método; los intervalos miden variación entre usuarios, no entre entrenamientos.
- Las comparaciones con SQN-Bias, SAC-B y WeightedCE no son pareadas.
- El tiempo de entrenamiento depende del equipo y de la carga; no es una medida de costo del método.

## Artefactos

`reports/sac_comparison/`: configuración, métricas, criterio de calidad, intervalos pareados, épocas, telemetría, frontera de re-ranking y manifiesto con hashes. Checkpoint, listas y métricas por usuario: `data/processed/runs/sac_clipped/full_T384_seed42` y `data/processed/runs/sac_clipped/eval_val_full_T384_seed42` (no versionados).
