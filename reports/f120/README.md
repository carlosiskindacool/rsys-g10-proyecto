# γ = 0 frente a γ = 0,5 en SQN-Bias (#120, F10.6)

Control del mecanismo temporal. Con γ = 0 el objetivo de Q es y = r: Q aprende solo la recompensa inmediata y
nada se propaga en el tiempo. Todo lo demás es la configuración congelada en
[ADR-016](../../docs/decisions/ADR-016-configuracion-sqn-bias-controles.md): desviación recortada al 15 %,
presupuesto de SQN-B, semilla 42. Validación temporal, Top-10, los 115.779 usuarios de validation.

Se ejecutaron 20 épocas. El mejor nDCG en la muestra de selección de 5.000 usuarios
ocurrió en la época 17 (contada desde 1), con 0.2050.
Máxima diferencia observada entre el objetivo y la recompensa por lote: 0.00e+00 (confirma y = r).

## Métricas en la cohorte completa

| scope | model | usuarios | nDCG@10 ↑ | Recall@10 ↑ | Mediana abs Δ (%) ↓ | Mediana Δ (%) [objetivo 0] |
|---|---|---|---|---|---|---|
| all | SQN-B | 115779 | 0.2047 | 0.0998 | 55.6772 | 15.3573 |
| niche | SQN-B | 38593 | 0.2061 | 0.1006 | 57.7959 | 16.8627 |
| middle | SQN-B | 38593 | 0.2126 | 0.0814 | 55.7957 | 13.8646 |
| mainstream | SQN-B | 38593 | 0.1952 | 0.1175 | 53.4191 | 15.3457 |
| all | SASRec | 115779 | 0.2030 | 0.0990 | 54.7699 | 12.8737 |
| niche | SASRec | 38593 | 0.2041 | 0.0996 | 56.5136 | 13.7528 |
| middle | SASRec | 38593 | 0.2106 | 0.0809 | 54.9795 | 11.8554 |
| mainstream | SASRec | 38593 | 0.1943 | 0.1167 | 53.0196 | 13.2433 |
| all | γ = 0 | 115779 | 0.2043 | 0.0995 | 55.2767 | 14.5009 |
| niche | γ = 0 | 38593 | 0.2059 | 0.1005 | 57.4030 | 15.7630 |
| middle | γ = 0 | 38593 | 0.2120 | 0.0808 | 55.3182 | 12.5922 |
| mainstream | γ = 0 | 38593 | 0.1950 | 0.1173 | 53.2566 | 15.1319 |
| all | γ = 0,5 | 115779 | 0.2053 | 0.0997 | 57.0901 | 20.6229 |
| niche | γ = 0,5 | 38593 | 0.2072 | 0.1000 | 60.4745 | 24.0374 |
| middle | γ = 0,5 | 38593 | 0.2132 | 0.0816 | 56.9862 | 19.2728 |
| mainstream | γ = 0,5 | 38593 | 0.1954 | 0.1173 | 54.5402 | 18.7605 |
| all | γ = 0 + re-ranking (λ=0.1) | 115779 | 0.1943 | 0.0931 | 2.1966 | 0.0645 |
| niche | γ = 0 + re-ranking (λ=0.1) | 38593 | 0.1954 | 0.0939 | 2.2176 | 0.0482 |
| middle | γ = 0 + re-ranking (λ=0.1) | 38593 | 0.2008 | 0.0747 | 2.0277 | 0.0502 |
| mainstream | γ = 0 + re-ranking (λ=0.1) | 38593 | 0.1866 | 0.1105 | 2.3409 | 0.1029 |
| all | γ = 0,5 + re-ranking (λ=0.1) | 115779 | 0.1955 | 0.0934 | 2.2035 | 0.1227 |
| niche | γ = 0,5 + re-ranking (λ=0.1) | 38593 | 0.1972 | 0.0943 | 2.2356 | 0.1210 |
| middle | γ = 0,5 + re-ranking (λ=0.1) | 38593 | 0.2022 | 0.0758 | 2.0463 | 0.1114 |
| mainstream | γ = 0,5 + re-ranking (λ=0.1) | 38593 | 0.1871 | 0.1101 | 2.3257 | 0.1429 |

## Criterio de calidad (ADR-010)

| group | nDCG referencia ↑ | nDCG candidato ↑ | Caída relativa (fracción) | eligible_users | passes | reference |
|---|---|---|---|---|---|---|
| all | 0.2030 | 0.2043 | -0.0064 | 115779 | True | SASRec |
| niche | 0.2041 | 0.2059 | -0.0091 | 38593 | True | SASRec |
| middle | 0.2106 | 0.2120 | -0.0066 | 38593 | True | SASRec |
| mainstream | 0.1943 | 0.1950 | -0.0034 | 38593 | True | SASRec |
| all | 0.2047 | 0.2043 | 0.0017 | 115779 | True | SQN-B |
| niche | 0.2061 | 0.2059 | 0.0010 | 38593 | True | SQN-B |
| middle | 0.2126 | 0.2120 | 0.0028 | 38593 | True | SQN-B |
| mainstream | 0.1952 | 0.1950 | 0.0013 | 38593 | True | SQN-B |

## Efecto frente a SQN-B

Intervalos pareados al 95 % por usuario (bootstrap de usuarios, no variación entre semillas). Una diferencia
negativa en el desajuste absoluto es una mejora. La columna de γ = 0,5 viene de
[reports/f54_full](../f54_full/README.md): mismo control, mismos usuarios y mismo bootstrap.
**Las dos columnas no están pareadas entre sí**: un solapamiento de intervalos no es un test de la diferencia.

| métrica | scope | γ = 0 − SQN-B | γ = 0,5 − SQN-B |
|---|---|---|---|
| abs_delta_median | all | -0.4006 [-0.6737, -0.1191] | +1.4129 [1.1083, 1.7122] |
| abs_delta_median | niche | -0.3929 [-0.9535, 0.1666] | +2.6786 [2.1007, 3.2198] |
| abs_delta_median | middle | -0.4775 [-0.9791, -0.0162] | +1.1905 [0.7021, 1.6372] |
| abs_delta_median | mainstream | -0.1625 [-0.6707, 0.3452] | +1.1211 [0.5936, 1.5830] |
| ndcg | all | -0.0004 [-0.0007, 0.0000] | +0.0006 [0.0002, 0.0010] |
| ndcg | niche | -0.0002 [-0.0009, 0.0005] | +0.0010 [0.0002, 0.0019] |
| ndcg | middle | -0.0006 [-0.0012, 0.0000] | +0.0006 [-0.0001, 0.0012] |
| ndcg | mainstream | -0.0003 [-0.0008, 0.0003] | +0.0002 [-0.0005, 0.0009] |

## Comparación pareada γ = 0 frente a γ = 0,5

| scope | metric | estimate | lo | hi |
|---|---|---|---|---|
| all | ndcg | -0.0010 | -0.0014 | -0.0005 |
| all | abs_delta_median | -1.8134 | -2.1024 | -1.4966 |
| niche | ndcg | -0.0012 | -0.0021 | -0.0004 |
| niche | abs_delta_median | -3.0715 | -3.6595 | -2.4519 |
| middle | ndcg | -0.0012 | -0.0019 | -0.0005 |
| middle | abs_delta_median | -1.6680 | -2.1703 | -1.2026 |
| mainstream | ndcg | -0.0005 | -0.0011 | 0.0002 |
| mainstream | abs_delta_median | -1.2836 | -1.7428 | -0.7901 |

## Pérdidas y tiempos por época

Promedios por época del monitor de entrenamiento. Tiempo medio por época: 22.1 min (mps); total 7.37 h. Los tiempos de γ = 0,5 se midieron en otra
máquina y no son comparables.

| epoch | ndcg | L_s | L_Q | q_sa_mean | reward_mean | grad_encoder | grad_q_head | epoch_seconds |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.1765 | 7.8745 | 0.6396 | 1.1820 | 1.3221 | 0.4664 | 1.1034 | 1346.1326 |
| 2 | 0.1897 | 6.3757 | 0.5368 | 1.2944 | 1.3222 | 0.5070 | 1.0443 | 1536.6445 |
| 3 | 0.1949 | 6.1178 | 0.4774 | 1.3003 | 1.3222 | 0.4819 | 0.8798 | 1346.8483 |
| 4 | 0.1986 | 5.9877 | 0.4419 | 1.3040 | 1.3222 | 0.4630 | 0.7732 | 1281.2658 |
| 5 | 0.2001 | 5.9034 | 0.4172 | 1.3059 | 1.3221 | 0.4483 | 0.6980 | 1178.8064 |
| 6 | 0.2011 | 5.8406 | 0.3977 | 1.3078 | 1.3222 | 0.4375 | 0.6410 | 1153.7304 |
| 7 | 0.2013 | 5.7933 | 0.3821 | 1.3089 | 1.3221 | 0.4289 | 0.5961 | 1152.4802 |
| 8 | 0.2034 | 5.7524 | 0.3700 | 1.3102 | 1.3222 | 0.4218 | 0.5607 | 1159.2947 |
| 9 | 0.2034 | 5.7193 | 0.3590 | 1.3109 | 1.3221 | 0.4159 | 0.5309 | 1264.7384 |
| 10 | 0.2032 | 5.6928 | 0.3501 | 1.3117 | 1.3222 | 0.4111 | 0.5057 | 1179.5878 |
| 11 | 0.2036 | 5.6670 | 0.3426 | 1.3121 | 1.3222 | 0.4075 | 0.4845 | 1178.6874 |
| 12 | 0.2035 | 5.6462 | 0.3357 | 1.3126 | 1.3222 | 0.4051 | 0.4656 | 1178.7367 |
| 13 | 0.2045 | 5.6266 | 0.3296 | 1.3131 | 1.3222 | 0.4028 | 0.4493 | 1170.4890 |
| 14 | 0.2039 | 5.6103 | 0.3244 | 1.3133 | 1.3222 | 0.4008 | 0.4347 | 1160.9888 |
| 15 | 0.2030 | 5.5940 | 0.3196 | 1.3137 | 1.3222 | 0.3990 | 0.4217 | 1150.2970 |
| 16 | 0.2044 | 5.5814 | 0.3152 | 1.3141 | 1.3222 | 0.3995 | 0.4099 | 1341.6534 |
| 17 | 0.2050 | 5.5680 | 0.3113 | 1.3143 | 1.3222 | 0.3980 | 0.3994 | 1617.2528 |
| 18 | 0.2042 | 5.5568 | 0.3078 | 1.3146 | 1.3221 | 0.3977 | 0.3898 | 1765.4810 |
| 19 | 0.2038 | 5.5465 | 0.3043 | 1.3147 | 1.3221 | 0.3972 | 0.3807 | 1636.0195 |
| 20 | 0.2042 | 5.5368 | 0.3013 | 1.3151 | 1.3222 | 0.3990 | 0.3726 | 1739.5955 |

## Con el mismo re-ranking

Re-ranking por mediana de F12.2 (top-100 propio, misma grilla de λ y misma tolerancia frente a SASRec),
con el λ que la regla de ADR-010 eligió para cada modelo en validation. Frontera completa en
[reranking.md](reranking.md). Diferencias pareadas por usuario γ = 0 − γ = 0,5:

| scope | metric | estimate | lo | hi |
|---|---|---|---|---|
| all | ndcg | -0.0012 | -0.0017 | -0.0008 |
| all | abs_delta_median | -0.0069 | -0.0367 | 0.0206 |
| all | delta_median | -0.0582 | -0.0701 | -0.0470 |
| niche | ndcg | -0.0017 | -0.0026 | -0.0009 |
| niche | abs_delta_median | -0.0179 | -0.0713 | 0.0380 |
| niche | delta_median | -0.0728 | -0.0913 | -0.0500 |
| middle | ndcg | -0.0014 | -0.0021 | -0.0007 |
| middle | abs_delta_median | -0.0186 | -0.0693 | 0.0333 |
| middle | delta_median | -0.0612 | -0.0765 | -0.0440 |
| mainstream | ndcg | -0.0005 | -0.0012 | 0.0003 |
| mainstream | abs_delta_median | 0.0152 | -0.0330 | 0.0701 |
| mainstream | delta_median | -0.0400 | -0.0620 | -0.0174 |

Para reproducir, ejecutar `python -m src.report.f120_gamma --gamma05-eval data/processed/runs/f54_full/evaluation`.
