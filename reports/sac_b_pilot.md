# Prepiloto SAC con B (#125, avance parcial)

Generado por `src.report.sac_b_pilot_report`. Solo validation; una semilla. Esta calibración no incorpora mitigación ni completa la comparación final.

## SQN-B ya estaba entrenado

Se reutilizó el checkpoint existente como contexto, sin volver a entrenarlo. Hashes de model/config/history sin cambios. Su presupuesto y el de SASRec son mayores que los de las corridas nuevas; no atribuir esas brechas al mecanismo SAC.

| model | nDCG@10 ↑ | Recall@10 ↑ | Mediana abs Δ (%) ↓ | original_n_train_users | original_max_epochs |
|---|---|---|---|---|---|
| SQN_B_existing | 0.2092 | 0.1000 | 56.1423 | 10000.0000 | 20.0000 |
| SASRec_existing | 0.2092 | 0.0998 | 54.1713 | 10000.0000 | 10.0000 |

## Diseño fijado antes de resultados

Configuración: `{'name': 'sac_b_calibration_v1', 'reward': {'discover': 1.0, 'relisten': 2.0}, 'gamma': 0.5, 'warmup_updates': [128, 384], 'train': {'n_train_users': 1000, 'n_val_users': 1000, 'limit': 65536, 'batch_size': 512, 'max_epochs': 6, 'patience': 6, 'lr': 0.001, 'seed': 42, 'log_every': 64, 'selection_start_update': 385}, 'monitor': {'enabled': True, 'every': 32, 'probe_every': 128}, 'bootstrap': {'n_boot': 1000, 'seed': 42, 'alpha': 0.05}}`. Mismo estado inicial, muestras, moneda/actualizaciones por copia y ventana de selección; 768 actualizaciones por corrida. Conteos finales por red: `{'a': 389, 'b': 379}`.

Coincidencia de snapshots SQN frente a warm-up SAC: `{'128': {'bitwise_equal': False, 'max_absolute_difference': 2.7252361178398132e-05}, '384': {'bitwise_equal': False, 'max_absolute_difference': 0.0002773962914943695}}`. Recarga de Top-K: `{'SQN_B_control': True, 'SAC_B_T128': True, 'SAC_B_T384': True}`.

El estado inicial coincide exactamente. Los snapshots posteriores de MPS presentan diferencias numéricas pequeñas incluso antes del cambio de fase; no se afirma identidad bit a bit de toda la trayectoria. El control transparente fue verificado bit a bit en CPU. Esta variación de entrenamiento no queda cubierta por el bootstrap de usuarios.

## Corridas de presupuesto comparable

| model | nDCG@10 ↑ | Recall@10 ↑ | Mediana abs Δ (%) ↓ | Mediana Δ (%) [objetivo 0] | trainer_seconds | Q negativos (%) |
|---|---|---|---|---|---|---|
| SQN_B_control | 0.0158 | 0.0047 | 871.6181 | 871.6181 | 110.7741 | 11.0921 |
| SAC_B_T128 | 0.0203 | 0.0066 | 710.4349 | 710.4349 | 113.0781 | 5.9488 |
| SAC_B_T384 | 0.0240 | 0.0079 | 671.6493 | 671.6493 | 132.7230 | 3.3239 |

Q negativos es el promedio de la fracción por batch en fase SAC; en el control SQN cubre toda la corrida y sus Q no ponderan CE. Los promedios abarcan ventanas distintas: retrasar SAC evita usar pesos tempranos, sin demostrar que cambie por sí mismo la trayectoria del crítico. El monitor promedia estadísticas por paso; no es una proporción de usuarios. Los tiempos del trainer incluyen validaciones/checkpoints/sondas; hubo verificaciones concurrentes durante parte del piloto. No son un benchmark puro de GPU.

Diferencia pareada de nDCG: SAC menos control SQN; IC95% por usuarios, sin variación de semillas ni ajuste por comparaciones exploratorias:

| model | estimate | lo | hi | eligible_users |
|---|---|---|---|---|
| SAC_B_T128 | 0.0045 | 0.0021 | 0.0072 | 1000 |
| SAC_B_T384 | 0.0082 | 0.0053 | 0.0114 | 1000 |

## Grupos de usuario

| model | scope | usuarios | nDCG@10 ↑ | Mediana abs Δ (%) ↓ | Mediana Δ (%) [objetivo 0] |
|---|---|---|---|---|---|
| SQN_B_control | niche | 342 | 0.0097 | 1508.1521 | 1508.1521 |
| SQN_B_control | middle | 294 | 0.0181 | 971.9140 | 971.9140 |
| SQN_B_control | mainstream | 364 | 0.0197 | 580.0619 | 580.0619 |
| SAC_B_T128 | niche | 342 | 0.0159 | 1212.6743 | 1212.6743 |
| SAC_B_T128 | middle | 294 | 0.0198 | 762.9414 | 762.9414 |
| SAC_B_T128 | mainstream | 364 | 0.0250 | 459.0424 | 459.0424 |
| SAC_B_T384 | niche | 342 | 0.0194 | 1166.0288 | 1166.0288 |
| SAC_B_T384 | middle | 294 | 0.0241 | 719.7263 | 719.7263 |
| SAC_B_T384 | mainstream | 364 | 0.0283 | 424.3299 | 424.3299 |

El CSV de scopes conserva además grupo × quintil de historial, elegibilidad y calidad regional de la suite final. Las regiones y perfiles se fijaron solo con train.

![Calidad, CE y diagnóstico de Q](figures/sac_b_pilot.png)

La línea vertical marca el inicio común de selección; las curvas anteriores también se registran. El total de pérdida no es comparable entre SQN y SAC porque el segundo pondera CE. Un Q negativo invierte la contribución supervisada de ese ejemplo; aquí se registra sin recortarlo ni desplazar la recompensa.

## Alcance y siguiente paso

El control permite interpretar diferencias a igual presupuesto. Los modelos existentes sirven como contexto y la regla de caída relativa <=5% frente a SASRec se conserva en quality_context.csv; su mayor presupuesto y la cohorte piloto impiden presentar este análisis como validación final. Los checkpoints seleccionados pueden preceder a la última época: comparar summary/epochs y sus estados guardados.

No se amplía automáticamente la grilla. Esta evidencia informa warm-up/escala/presupuesto con B; no congela una configuración para una recompensa distinta. #49/#50, #56/#57 y #64 siguen definiendo la mitigación; #127/control ponderado y #123/frontera siguen requeridos para el alcance completo de #125. Test no se usó.

## Presupuesto para planificar corridas

SQN-B existente registró 5.37 horas. Escalar solo por actualizaciones al mismo máximo de 20 épocas da estas referencias aproximadas:

| model | lower_hours | upper_hours |
|---|---|---|
| SQN_B_control | 5.4490 | 5.6084 |
| SAC_B_T128 | 5.5623 | 5.7251 |
| SAC_B_T384 | 6.5286 | 6.7197 |

Son extrapolaciones, no tiempos garantizados: cambian tamaño de train/validation, carga del equipo y costo de preparación. Usar el manifiesto para repartir corridas y medir una época en cada equipo. Estos pilotos no equivalen al entrenamiento completo.

## Reproducción

```bash
.venv/bin/python -m src.report.sac_b_pilot --device mps
.venv/bin/python -m src.report.sac_b_pilot_report --run-dir data/processed/runs/sac_b_pilot/v1
```

El runner reutiliza solo corridas completas con hashes/spec/split idénticos. No reanuda optimizadores ni sobrescribe resultados parciales. Los CSV/JSON contienen detalle, configuración y hashes; los checkpoints y listas permanecen en data/processed según la política del repo.
