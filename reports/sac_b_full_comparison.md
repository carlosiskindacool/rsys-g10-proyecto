# SAC-B T384 frente al SQN-B existente

Generado por `src.report.sac_b_full_compare`. Solo validation, modelos entrenados con train; sin nueva evaluación ni decisiones con test.

## Configuración y entrenamiento

Se conserva el checkpoint SQN-B existente. SAC usa B=(1,2), gamma0.5, la misma arquitectura, seed42, muestras de10000 usuarios train/5000 val, batch512, lr0.001 y máximo20 épocas/paciencia6. T384 se eligió como candidato en el piloto B. La selección usa nDCG de validation; por eso los intervalos siguientes están condicionados a esas decisiones y a una sola corrida por método.

| model | epochs_run | best_epoch_1based | status | hours |
|---|---|---|---|---|
| SQN_B | 20 | 17 | ok | 5.3718 |
| SAC_B | 20 | 18 | ok | 5.5947 |

Se informa el número real de épocas: el mismo presupuesto máximo/parada no garantiza idénticas actualizaciones si una corrida para antes. Adam continuo y MSE completa conservan las adaptaciones declaradas en ADR-012. Q crudo no se recorta ni normaliza.

## Evaluación común

115,779 usuarios, catálogo completo menos historial previo, Top10. Los tres checkpoints se reevaluaron en el mismo entorno, en bloques de historias; no se reentrenaron las referencias. Popularidad, perfiles, regiones, grupos y quintiles se fijan solo con train.

| model | nDCG@10 ↑ | Recall@10 ↑ | Mediana abs Δ (%) ↓ | Mediana Δ (%) [objetivo 0] | p25 Δ (%) | p75 Δ (%) |
|---|---|---|---|---|---|---|
| SAC_B | 0.2036 | 0.0993 | 56.4495 | 18.3664 | -33.0963 | 109.8098 |
| SQN_B | 0.2047 | 0.0998 | 55.6772 | 15.3573 | -35.0020 | 104.3922 |
| SASRec | 0.2030 | 0.0990 | 54.7699 | 12.8737 | -36.2686 | 99.8847 |

Diferencias pareadas SAC-B menos SQN-B. En magnitud del desajuste, valores negativos favorecen SAC; el signo de delta tiene referencia cero, no un objetivo de minimizarlo sin límite. IC95% por usuarios; no son variación entre semillas ni prueba causal o de no inferioridad:

| metric | estimate | lo | hi | eligible_users |
|---|---|---|---|---|
| ndcg | -0.0011 | -0.0015 | -0.0007 | 115779 |
| recall | -0.0005 | -0.0009 | 0.0000 | 115779 |
| abs_delta_median | 0.7723 | 0.4837 | 1.0752 | 115779 |
| delta_median | 3.0091 | 2.5112 | 3.5966 | 115779 |

## Calidad por grupo y criterio acordado

| model | scope | usuarios | nDCG@10 ↑ | Mediana abs Δ (%) ↓ | Mediana Δ (%) [objetivo 0] |
|---|---|---|---|---|---|
| SAC_B | niche | 38593 | 0.2041 | 58.9923 | 19.2715 |
| SAC_B | middle | 38593 | 0.2112 | 56.2109 | 16.7946 |
| SAC_B | mainstream | 38593 | 0.1954 | 54.4022 | 19.0114 |
| SQN_B | niche | 38593 | 0.2061 | 57.7959 | 16.8627 |
| SQN_B | middle | 38593 | 0.2126 | 55.7957 | 13.8646 |
| SQN_B | mainstream | 38593 | 0.1952 | 53.4191 | 15.3457 |
| SASRec | niche | 38593 | 0.2041 | 56.5136 | 13.7528 |
| SASRec | middle | 38593 | 0.2106 | 54.9795 | 11.8554 |
| SASRec | mainstream | 38593 | 0.1943 | 53.0196 | 13.2433 |

| model | group | nDCG referencia ↑ | nDCG candidato ↑ | Caída relativa (fracción) | eligible_users | passes |
|---|---|---|---|---|---|---|
| SQN_B | all | 0.2030 | 0.2047 | -0.0082 | 115779 | True |
| SQN_B | niche | 0.2041 | 0.2061 | -0.0101 | 38593 | True |
| SQN_B | middle | 0.2106 | 0.2126 | -0.0094 | 38593 | True |
| SQN_B | mainstream | 0.1943 | 0.1952 | -0.0048 | 38593 | True |
| SAC_B | all | 0.2030 | 0.2036 | -0.0027 | 115779 | True |
| SAC_B | niche | 0.2041 | 0.2041 | -0.0002 | 38593 | True |
| SAC_B | middle | 0.2106 | 0.2112 | -0.0027 | 38593 | True |
| SAC_B | mainstream | 0.1943 | 0.1954 | -0.0054 | 38593 | True |

El criterio de calidad mantiene caída relativa <=5% frente a SASRec globalmente y en los tres grupos. El CSV de scopes incluye grupo × quintil, elegibilidad y calidad regional; el CSV paired conserva los intervalos por scope y métricas regionales.

![Entrenamiento y diagnóstico](figures/sac_b_full_comparison.png)

Una caída de la pérdida total no demuestra mejor recomendación: SAC cambia su escala al ponderar CE. Los pesos negativos invierten la contribución supervisada de esos ejemplos; su frecuencia y las curvas se conservan sin transformaciones silenciosas.

## Verificación y alcance

| model | checkpoint_selection_users | training_best_ndcg | reevaluated_ndcg | difference |
|---|---|---|---|---|
| SAC_B | 5000 | 0.2047 | 0.2047 | 0.0000 |
| SQN_B | 5000 | 0.2060 | 0.2060 | 0.0000 |
| SASRec | 5000 | 0.2049 | 0.2049 | 0.0000 |

La tabla anterior contrasta el checkpoint reevaluado en la muestra original de selección con la métrica de sus logs; cualquier diferencia queda visible. Los checkpoints y los archivos SQN-B de referencia conservan hashes. Las listas y métricas por usuario están en el directorio de evaluación del experimento y no reemplazan los archivos históricos.

Este contraste estudia el mecanismo con B, que no contiene señal anti-sesgo. Una mejora observada de desajuste no prueba por sí sola mitigación competitiva ni se transfiere automáticamente a otra recompensa. Faltan réplicas, recompensas anti-sesgo seleccionadas, el control supervisado y la comparación con re-ranking del alcance completo #125.

## Reproducción

```bash
.venv/bin/python -m src.report.sac_b_full_compare
```

Entrenamiento: `/Users/eayaach/Documents/Decimo-Semestre/RSYS/code/rsys-g10-proyecto/data/processed/runs/temporal/val/SAC_B_T384_seed42`. Registro vivo/log: `/Users/eayaach/Documents/Decimo-Semestre/RSYS/code/rsys-g10-proyecto/data/processed/runs/sac_b_full/T384_seed42`. Checkpoints: `{'SAC_B': 'c4d54ecfa7f8dcb2314c395e457c53cc08cc882acba5ead744f78485a9b26545', 'SQN_B': '8f1732606da9f9f992b524942fda73da9a476bcbcfcfa6fa1bbac2725f4af5d2', 'SASRec': '051f818d52bca81088b20de90e8134e7552bcd4f2944bceda79bbe60eeda725d'}`.
