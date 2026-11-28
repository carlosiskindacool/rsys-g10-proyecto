# SQN con razón simétrica al presupuesto completo de SQN-B

Seguimiento exploratorio del piloto #54. Una semilla (42), validación temporal y Top-10.
La candidata se eligió después del piloto. Se mantuvieron el alfa calibrado y el protocolo de SQN-B.
Se ejecutaron 19 épocas. El mejor nDCG en la muestra de selección de 5.000 usuarios ocurrió en la época 13.

| scope | model | usuarios | nDCG@10 ↑ | Recall@10 ↑ | Mediana abs Δ (%) ↓ | Mediana Δ (%) [objetivo 0] |
|---|---|---|---|---|---|---|
| all | SQN | 115779 | 0.2047 | 0.0998 | 55.6772 | 15.3573 |
| niche | SQN | 38593 | 0.2061 | 0.1006 | 57.7959 | 16.8627 |
| middle | SQN | 38593 | 0.2126 | 0.0814 | 55.7957 | 13.8646 |
| mainstream | SQN | 38593 | 0.1952 | 0.1175 | 53.4191 | 15.3457 |
| all | SASRec | 115779 | 0.2030 | 0.0990 | 54.7699 | 12.8737 |
| niche | SASRec | 38593 | 0.2041 | 0.0996 | 56.5136 | 13.7528 |
| middle | SASRec | 38593 | 0.2106 | 0.0809 | 54.9795 | 11.8554 |
| mainstream | SASRec | 38593 | 0.1943 | 0.1167 | 53.0196 | 13.2433 |
| all | symmetric_ratio_15pct | 115779 | 0.2045 | 0.0995 | 58.7495 | 25.0000 |
| niche | symmetric_ratio_15pct | 38593 | 0.2058 | 0.0993 | 61.8467 | 29.1749 |
| middle | symmetric_ratio_15pct | 38593 | 0.2125 | 0.0812 | 58.6744 | 23.1756 |
| mainstream | symmetric_ratio_15pct | 38593 | 0.1952 | 0.1179 | 56.2794 | 22.8341 |

## Criterio de calidad

| group | nDCG referencia ↑ | nDCG candidato ↑ | Caída relativa (fracción) | eligible_users | passes | reference |
|---|---|---|---|---|---|---|
| all | 0.2047 | 0.2045 | 0.0008 | 115779 | True | SQN |
| niche | 0.2061 | 0.2058 | 0.0016 | 38593 | True | SQN |
| middle | 0.2126 | 0.2125 | 0.0007 | 38593 | True | SQN |
| mainstream | 0.1952 | 0.1952 | -0.0001 | 38593 | True | SQN |
| all | 0.2030 | 0.2045 | -0.0074 | 115779 | True | SASRec |
| niche | 0.2041 | 0.2058 | -0.0085 | 38593 | True | SASRec |
| middle | 0.2106 | 0.2125 | -0.0087 | 38593 | True | SASRec |
| mainstream | 0.1943 | 0.1952 | -0.0048 | 38593 | True | SASRec |

La tolerancia acordada es una caída relativa máxima de 5% en nDCG frente a SASRec en las cuatro filas.
SQN-B es el control para estimar el efecto de agregar la recompensa.

## Diferencias de la candidata frente a SQN-B

Intervalos pareados al 95% por usuario. Una diferencia negativa en el desajuste absoluto favorece a la candidata.

| scope | metric | estimate | lo | hi |
|---|---|---|---|---|
| all | ndcg | -0.0002 | -0.0006 | 0.0003 |
| all | abs_delta_median | 3.0723 | 2.7762 | 3.4013 |
| niche | ndcg | -0.0003 | -0.0012 | 0.0005 |
| niche | abs_delta_median | 4.0508 | 3.4641 | 4.7015 |
| middle | ndcg | -0.0001 | -0.0008 | 0.0006 |
| middle | abs_delta_median | 2.8786 | 2.3621 | 3.4972 |
| mainstream | ndcg | 0.0000 | -0.0007 | 0.0007 |
| mainstream | abs_delta_median | 2.8603 | 2.2582 | 3.3345 |

## Comparación en los 1.000 usuarios originales del piloto

Se omite: las listas del piloto no están disponibles en la máquina que generó este reporte (`data/processed/runs/f54/B`, `data/processed/runs/f54/symmetric_ratio_15pct`).

[Evolución de la calidad en los mismos 5.000 usuarios](epochs.csv).

Para reproducir la evaluación, ejecutar `python -m src.report.sqn_full_reward --case symmetric_ratio_15pct --run-dir data/processed/runs/f64_full/symmetric_ratio_15pct --eval-dir data/processed/runs/f64_full/evaluation_symmetric_ratio_15pct --out reports/f64_full`.
El manifiesto registra la configuración completa, los checkpoints y la verificación de recarga.
