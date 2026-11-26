# Piloto SQN de recompensas de popularidad · #54

Ninguna candidata reduce el desajuste global frente a B cumpliendo el límite de calidad acordado.

Validación pareada sobre 1000 usuarios. Semilla 42, seis épocas, Top-10 original, mejor época por nDCG@10. El desajuste es la mediana entre usuarios de la desviación absoluta porcentual respecto a su historial. difference_pp es candidata menos SQN-B del mismo piloto.

| case | alpha | best_epoch | ndcg | recall | abs_delta | difference_pp | signed_delta | passes_SASRec | passes_B |
|---|---|---|---|---|---|---|---|---|---|
| B | 0.0000 | 6 | 0.0155 | 0.0047 | 866.9111 | 0.0000 | 866.9111 | False | True |
| relative_clipped_5pct | 0.1096 | 6 | 0.0159 | 0.0049 | 792.4124 | -74.4987 | 792.4124 | False | True |
| relative_clipped_15pct | 0.3287 | 6 | 0.0177 | 0.0057 | 757.1695 | -109.7416 | 757.1695 | False | True |
| symmetric_ratio_5pct | 0.1771 | 6 | 0.0162 | 0.0048 | 827.2178 | -39.6933 | 827.2178 | False | True |
| symmetric_ratio_15pct | 0.5312 | 6 | 0.0168 | 0.0049 | 742.3630 | -124.5481 | 742.3630 | False | True |

## Calidad global y por grupo

Caída relativa en fracción respecto a cada referencia (negativa = mejora). ADR-010 requiere ≤0,05 frente al SASRec de referencia en las cuatro columnas. Se muestran también los cambios frente al control SQN-B entrenado con el mismo presupuesto. El SASRec histórico usó 10.000 usuarios de train; todas las métricas aquí usan los mismos 1.000 usuarios de validación.

| reference | case | all | mainstream | middle | niche |
|---|---|---|---|---|---|
| B | B | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| B | relative_clipped_15pct | -0.1404 | -0.1531 | -0.1044 | -0.1704 |
| B | relative_clipped_5pct | -0.0238 | -0.0162 | -0.0264 | -0.0362 |
| B | symmetric_ratio_15pct | -0.0780 | -0.0704 | 0.0244 | -0.2591 |
| B | symmetric_ratio_5pct | -0.0397 | -0.0478 | -0.0319 | -0.0347 |
| SASRec | B | 0.9257 | 0.9033 | 0.9157 | 0.9561 |
| SASRec | relative_clipped_15pct | 0.9152 | 0.8885 | 0.9069 | 0.9487 |
| SASRec | relative_clipped_5pct | 0.9239 | 0.9017 | 0.9135 | 0.9545 |
| SASRec | symmetric_ratio_15pct | 0.9199 | 0.8965 | 0.9177 | 0.9448 |
| SASRec | symmetric_ratio_5pct | 0.9227 | 0.8987 | 0.9130 | 0.9546 |

## Cambio del desajuste por grupo

Diferencia de medianas de |Δ| frente a SQN-B, en puntos porcentuales; valores negativos indican menor desajuste.

| case | all | mainstream | middle | niche |
|---|---|---|---|---|
| relative_clipped_15pct | -109.7416 | -49.1464 | -71.5415 | -180.0008 |
| relative_clipped_5pct | -74.4987 | -55.4410 | -26.2387 | -109.1307 |
| symmetric_ratio_15pct | -124.5481 | -67.4151 | -75.1244 | -180.8534 |
| symmetric_ratio_5pct | -39.6933 | -25.0121 | -12.8383 | -68.7669 |

IC 95% de la diferencia global en puntos porcentuales, bootstrap pareado sobre usuarios:

| case | estimate | lo | hi |
|---|---|---|---|
| relative_clipped_5pct | -74.4987 | -91.4910 | -49.9804 |
| relative_clipped_15pct | -109.7416 | -132.2616 | -79.9754 |
| symmetric_ratio_5pct | -39.6933 | -58.5641 | -13.8566 |
| symmetric_ratio_15pct | -124.5481 | -146.9926 | -96.1839 |

SASRec obtiene 0.20918 de nDCG global en esta cohorte y el control B 0.01555. La brecha ya aparece con la recompensa de relevancia. El presupuesto y la muestra de entrenamiento de SASRec y del piloto difieren, por lo que la comparación con B es la que permite estudiar el cambio de recompensa en condiciones pareadas.

## Entrenamiento

| case | seconds | updates | epoch1_seconds | ce_last_window | td_last_window | max_window_q99 | max_window_grad | max_probe_td_grad | reward_window_min | reward_window_max |
|---|---|---|---|---|---|---|---|---|---|---|
| B | 113.1275 | 768 | 20.5653 | 10.0095 | 1.0928 | 3.4880 | 2.0878 | 0.7099 | 1.5101 | 1.5227 |
| relative_clipped_5pct | 128.5689 | 768 | 20.4121 | 9.9945 | 1.0616 | 3.5228 | 2.0209 | 0.6420 | 1.4421 | 1.4549 |
| relative_clipped_15pct | 124.0739 | 768 | 21.1733 | 9.9036 | 0.9404 | 3.3970 | 1.8912 | 0.6464 | 1.3059 | 1.3210 |
| symmetric_ratio_5pct | 121.3734 | 768 | 21.5309 | 9.9697 | 1.0063 | 3.3957 | 2.0214 | 0.6364 | 1.4424 | 1.4554 |
| symmetric_ratio_15pct | 116.6554 | 768 | 20.8278 | 9.9178 | 0.9272 | 3.4241 | 1.8940 | 0.6691 | 1.3069 | 1.3224 |

![Validación por época](f54_pilot/validation.png)

Los monitores registran ventanas de 25 pasos y sondas de gradiente cada 50. Los [rangos de reward por transición](f54_calibration/distributions.csv) corresponden a estos mismos ejemplos. Las tablas incluyen [grupos, quintiles y métricas regionales](f54_pilot/strata.csv), [bootstrap pareado frente a B](f54_pilot/paired.csv) y [huellas de checkpoints y listas](f54_pilot/manifest.json). Los IC cuantifican variación entre usuarios con el checkpoint seleccionado sobre esta muestra. La incertidumbre entre semillas y el efecto en test quedan abiertos.

Reproducir con los [cinco comandos congelados](f54_calibration/README.md) y `.venv/bin/python -m src.report.reward_study`.
