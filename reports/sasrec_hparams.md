# Búsqueda de hiperparámetros de SASRec (F5.3)

_Generado por `src/report/sasrec_hparams.py`. Todas las cifras salen del código y se miden en el corte `val` ([ADR-007](../docs/decisions/ADR-007-protocolo-evaluacion.md)); el corte `test` no se consulta._

## Protocolo

- **Pérdida:** cross-entropy sobre los 56.512 ítems con lo ya escuchado oculto, en cada descubrimiento de train (ADR-001, ADR-002). **Optimizador:** Adam, lr fijo, sin weight decay.
- **Validación:** nDCG@10 y Recall@10 en `val` sobre 5,000 usuarios fijos (seed 43), la misma muestra para todo modelo. Se queda el mejor nDCG@10 por época; para tras `patience` validaciones sin mejora.
- **Búsqueda:** muestra de 1,000 usuarios de entrenamiento, hasta 5 épocas (patience 2); un hiperparámetro a la vez respecto de la base (lr 0.001, d 64, batch 256, W 50, 2 capas, 2 cabezas, dropout 0.2). `heads` divide a todos los `d`.
- **Batch y lr:** el batch se prueba con el lr de la base («batch») y con el lr escalado por √(batch/batch_base) («batch + lr√»).
- **Dispositivo:** `mps`. Las semillas fijan inicialización y orden; en aceleradores los resultados pueden variar levemente entre corridas.

## Resultados de la búsqueda (val)

| Factor | Valor | lr | d | batch | W | Mejor época | Épocas | nDCG@10 | Recall@10 | Tiempo (min) | Estado | Δ nDCG vs base |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | — | 1.0e-03 | 64 | 256 | 50 | 3 | 5 | 0.1527 | 0.0758 | 4.7 | early_stop | +0.0% |
| lr | 0.0003 | 3.0e-04 | 64 | 256 | 50 | 5 | 5 | 0.1488 | 0.0739 | 5.4 | ok | -2.5% |
| lr | 0.003 | 3.0e-03 | 64 | 256 | 50 | 3 | 5 | 0.1505 | 0.0748 | 4.9 | early_stop | -1.4% |
| d | 32 | 1.0e-03 | 32 | 256 | 50 | 5 | 5 | 0.1500 | 0.0742 | 20.8 | ok | -1.7% |
| d | 128 | 1.0e-03 | 128 | 256 | 50 | 2 | 4 | 0.1482 | 0.0728 | 6.9 | early_stop | -2.9% |
| batch | 128 | 1.0e-03 | 64 | 128 | 50 | 3 | 5 | 0.1516 | 0.0749 | 6.9 | early_stop | -0.7% |
| batch + lr√ | 128 / 7.1e-04 | 7.1e-04 | 64 | 128 | 50 | 3 | 5 | 0.1516 | 0.0755 | 6.8 | early_stop | -0.7% |
| batch | 512 | 1.0e-03 | 64 | 512 | 50 | 4 | 5 | 0.1550 | 0.0769 | 13.8 | ok | +1.5% |
| batch + lr√ | 512 / 1.4e-03 | 1.4e-03 | 64 | 512 | 50 | 3 | 5 | 0.1527 | 0.0750 | 4.4 | early_stop | +0.0% |
| W | 100 | 1.0e-03 | 64 | 256 | 100 | 3 | 5 | 0.1524 | 0.0749 | 8.0 | early_stop | -0.2% |
| W | 200 | 1.0e-03 | 64 | 256 | 200 | 3 | 5 | 0.1499 | 0.0747 | 17.5 | early_stop | -1.8% |

Mejor configuración: **SASRec_w50_d64_l2_h2_lr1.0e-03_b512_u1000** (nDCG@10 0.1550).

Limitación: es una búsqueda de un factor a la vez con una muestra pequeña y pocas épocas; no explora interacciones entre hiperparámetros (salvo batch × lr) y favorece configuraciones que aprenden rápido.

## Modelo final y referencia (val, mismos usuarios)

SASRec final: muestra de 10,000 usuarios de entrenamiento, hasta 10 épocas, mejor época 8, estado `ok`, 97 min. Checkpoint: `data/processed/runs/temporal/val/SASRec/model.pt`.

| Modelo | nDCG@10 | Recall@10 |
|---|---|---|
| SASRec (final) | 0.2049 | 0.10314 |
| MostPopular | 0.0213 | 0.00704 |
| ItemKNN | 0.0902 | 0.05713 |

SASRec supera a MostPopular e ItemKNN en nDCG@10.

### Curva de validación del modelo final

| Época | nDCG@10 | Recall@10 | Minutos |
|---|---|---|---|
| época 1 | 0.1913 | 0.0935 | 9.6801 |
| época 2 | 0.1989 | 0.0982 | 19.3635 |
| época 3 | 0.2014 | 0.0999 | 29.0198 |
| época 4 | 0.2014 | 0.1000 | 38.6787 |
| época 5 | 0.2022 | 0.1000 | 48.3016 |
| época 6 | 0.2033 | 0.1004 | 57.9407 |
| época 7 | 0.2043 | 0.1017 | 67.6174 |
| época 8 | 0.2049 | 0.1031 | 77.3134 |
| época 9 | 0.2033 | 0.1014 | 87.0017 |
| época 10 | 0.2042 | 0.1019 | 96.7246 |

## Configuración elegida

lr **1.0e-03**, d **64**, batch **512**, W **50**, 2 capas, 2 cabezas, dropout 0.2.
