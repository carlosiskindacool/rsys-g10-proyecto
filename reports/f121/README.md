# Control supervisado ponderado · #121

Validación temporal sobre 115,779 usuarios, Top-10, semilla 42. SASRec es la referencia directa. SQN-B y SQN con la señal recortada sitúan el resultado frente a los controles de RL.

Se ejecutaron 10 épocas en 1.89 horas de entrenamiento. El checkpoint corresponde a la época 8. Los parámetros y las muestras coinciden con los del SASRec histórico. WeightedCE pondera la pérdida por la recompensa recortada al 15% dividida por la media del lote.

## Frente a SASRec

| Grupo | Δ nDCG relativo (%) | Δ desajuste (pp) | IC95% inferior | IC95% superior | Cumple tolerancia 5% |
|---|---|---|---|---|---|
| all | -0.1464 | -2.1256 | -2.3918 | -1.8474 | True |
| niche | -0.1080 | -1.4433 | -1.9586 | -0.9053 | True |
| middle | -0.3119 | -2.8857 | -3.3433 | -2.4348 | True |
| mainstream | -0.0075 | -1.6534 | -2.1633 | -1.1795 | True |

Las diferencias de desajuste son puntos porcentuales. Valores negativos indican listas más cercanas al historial. La tolerancia se aplica a nDCG@10 global y en cada grupo. Los intervalos pareados cubren variación entre usuarios para esta semilla.

## Métricas de cada modelo

| scope | model | usuarios | nDCG@10 ↑ | Recall@10 ↑ | Mediana abs Δ (%) ↓ | Mediana Δ (%) [objetivo 0] |
|---|---|---|---|---|---|---|
| all | SASRec | 115779 | 0.2030 | 0.0990 | 54.7699 | 12.8737 |
| niche | SASRec | 38593 | 0.2041 | 0.0996 | 56.5136 | 13.7528 |
| middle | SASRec | 38593 | 0.2106 | 0.0809 | 54.9795 | 11.8554 |
| mainstream | SASRec | 38593 | 0.1943 | 0.1167 | 53.0196 | 13.2433 |
| all | SQN-B | 115779 | 0.2047 | 0.0998 | 55.6772 | 15.3573 |
| niche | SQN-B | 38593 | 0.2061 | 0.1006 | 57.7959 | 16.8627 |
| middle | SQN-B | 38593 | 0.2126 | 0.0814 | 55.7957 | 13.8646 |
| mainstream | SQN-B | 38593 | 0.1952 | 0.1175 | 53.4191 | 15.3457 |
| all | SQN recortada 15% | 115779 | 0.2053 | 0.0997 | 57.0901 | 20.6229 |
| niche | SQN recortada 15% | 38593 | 0.2072 | 0.1000 | 60.4745 | 24.0374 |
| middle | SQN recortada 15% | 38593 | 0.2132 | 0.0816 | 56.9862 | 19.2728 |
| mainstream | SQN recortada 15% | 38593 | 0.1954 | 0.1173 | 54.5402 | 18.7605 |
| all | WeightedCE | 115779 | 0.2027 | 0.0987 | 52.6443 | 11.5208 |
| niche | WeightedCE | 38593 | 0.2038 | 0.0990 | 55.0704 | 14.1703 |
| middle | WeightedCE | 38593 | 0.2100 | 0.0806 | 52.0938 | 9.8621 |
| mainstream | WeightedCE | 38593 | 0.1943 | 0.1166 | 51.3662 | 10.4905 |

[Intervalos frente a las tres referencias](paired.csv) · [Resultados por quintil de historial](metrics.csv) · [Evolución por época](epochs.csv) · [Manifiesto](manifest.json).

[Frontera de reordenamiento](reranking.md) · [Comandos de reproducción](protocol.md).

Para reproducir este informe, ejecutar `python -m src.report.weighted_ce_comparison` con las listas y los checkpoints locales.
