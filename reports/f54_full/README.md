# SQN con desviación recortada al presupuesto completo de SQN-B

Seguimiento exploratorio del piloto #54. Una semilla (42), validación temporal y Top-10.
La candidata se eligió después del piloto. Se mantuvieron el alfa calibrado y el protocolo de SQN-B.
Se ejecutaron 20 épocas. El mejor nDCG en la muestra de selección de 5.000 usuarios ocurrió en la época 16.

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
| all | relative_clipped_15pct | 115779 | 0.2053 | 0.0997 | 57.0901 | 20.6229 |
| niche | relative_clipped_15pct | 38593 | 0.2072 | 0.1000 | 60.4745 | 24.0374 |
| middle | relative_clipped_15pct | 38593 | 0.2132 | 0.0816 | 56.9862 | 19.2728 |
| mainstream | relative_clipped_15pct | 38593 | 0.1954 | 0.1173 | 54.5402 | 18.7605 |

## Criterio de calidad

| group | nDCG referencia ↑ | nDCG candidato ↑ | Caída relativa (fracción) | eligible_users | passes | reference |
|---|---|---|---|---|---|---|
| all | 0.2047 | 0.2053 | -0.0030 | 115779 | True | SQN |
| niche | 0.2061 | 0.2072 | -0.0050 | 38593 | True | SQN |
| middle | 0.2126 | 0.2132 | -0.0028 | 38593 | True | SQN |
| mainstream | 0.1952 | 0.1954 | -0.0010 | 38593 | True | SQN |
| all | 0.2030 | 0.2053 | -0.0111 | 115779 | True | SASRec |
| niche | 0.2041 | 0.2072 | -0.0152 | 38593 | True | SASRec |
| middle | 0.2106 | 0.2132 | -0.0122 | 38593 | True | SASRec |
| mainstream | 0.1943 | 0.1954 | -0.0058 | 38593 | True | SASRec |

La tolerancia acordada es una caída relativa máxima de 5% en nDCG frente a SASRec en las cuatro filas.
SQN-B es el control para estimar el efecto de agregar la recompensa.

## Diferencias de la candidata frente a SQN-B

Intervalos pareados al 95% por usuario. Una diferencia negativa en el desajuste absoluto favorece a la candidata.

| scope | metric | estimate | lo | hi |
|---|---|---|---|---|
| all | ndcg | 0.0006 | 0.0002 | 0.0010 |
| all | abs_delta_median | 1.4129 | 1.1083 | 1.7122 |
| niche | ndcg | 0.0010 | 0.0002 | 0.0019 |
| niche | abs_delta_median | 2.6786 | 2.1007 | 3.2198 |
| middle | ndcg | 0.0006 | -0.0001 | 0.0012 |
| middle | abs_delta_median | 1.1905 | 0.7021 | 1.6372 |
| mainstream | ndcg | 0.0002 | -0.0005 | 0.0009 |
| mainstream | abs_delta_median | 1.1211 | 0.5936 | 1.5830 |

## Comparación en los 1.000 usuarios originales del piloto

| presupuesto | modelo | usuarios | nDCG@10 ↑ | Mediana abs Δ (%) ↓ |
|---|---|---|---|---|
| piloto | SQN | 1000 | 0.0155 | 866.9111 |
| completo | SQN | 1000 | 0.2092 | 56.1423 |
| piloto | relative_clipped_15pct | 1000 | 0.0177 | 757.1695 |
| completo | relative_clipped_15pct | 1000 | 0.2106 | 56.6423 |

Las cuatro filas evalúan a las mismas personas. Los presupuestos cambian tanto la muestra de entrenamiento como el número de actualizaciones.

[Evolución de la calidad en los mismos 5.000 usuarios](epochs.csv).

Para reproducir la evaluación, ejecutar `python -m src.report.sqn_full_reward`.
El manifiesto registra la configuración completa, los checkpoints y la verificación de recarga.
