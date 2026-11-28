# Calibración de recompensas SQN · F9.1/F9.2

Train: 1000 usuarios, semilla 42, 393216 exposiciones a transiciones (243679 distintas). Perfiles inválidos en esas exposiciones: 0. Se usa el orden de los lotes del piloto en sus seis épocas. Cada aparición tiene el peso que tendrá durante el entrenamiento.

## Intensidades congeladas

Se fijaron de antemano reducciones relativas medias de B del 5% y 15%. La primera deja una perturbación pequeña y la segunda triplica su fuerza para distinguir una respuesta a la intensidad. Usamos α = η / media(c/B), redondeado a seis decimales. Para un perfil inválido c=0. Cada costo conserva su escala original [0,1]. En la tabla, attenuation es una fracción, y sd es la desviación estándar de la recompensa.

| name | alpha | mean | sd | min | max | nonpositive | attenuation |
|---|---|---|---|---|---|---|---|
| B | 0.000000 | 1.5167 | 0.4997 | 1.0000 | 2.0000 | 0 | 0.0000 |
| relative_clipped_5pct | 0.109561 | 1.4490 | 0.5001 | 0.8904 | 2.0000 | 0 | 0.0500 |
| relative_clipped_15pct | 0.328683 | 1.3136 | 0.5087 | 0.6713 | 2.0000 | 0 | 0.1500 |
| symmetric_ratio_5pct | 0.177060 | 1.4494 | 0.5019 | 0.8230 | 2.0000 | 0 | 0.0500 |
| symmetric_ratio_15pct | 0.531180 | 1.3148 | 0.5171 | 0.4691 | 2.0000 | 0 | 0.1500 |

Todas las α son menores que uno. Con B en {1,2}, la recompensa permanece entre 1−α y 2 y las reescuchas siguen por encima de todos los descubrimientos sin repetición. Los pesos supervisados inmediatos pueden usar esta escala positiva; el signo de Q estimado en SAC debe medirse por separado.

## Diferencias que conserva la calibración

Atenuación media por grupo de usuario y por clase B. Los porcentajes objetivo se igualan globalmente por transición.

| name | B=1 | B=2 | all | mainstream | middle | niche |
|---|---|---|---|---|---|---|
| B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| relative_clipped_15pct | 0.2004 | 0.1028 | 0.1500 | 0.1456 | 0.1497 | 0.1522 |
| relative_clipped_5pct | 0.0668 | 0.0343 | 0.0500 | 0.0485 | 0.0499 | 0.0507 |
| symmetric_ratio_15pct | 0.2028 | 0.1006 | 0.1500 | 0.1409 | 0.1491 | 0.1548 |
| symmetric_ratio_5pct | 0.0676 | 0.0335 | 0.0500 | 0.0470 | 0.0497 | 0.0516 |

[Distribuciones, extremos y saturación de cada costo](distributions.csv).

## Sondeo de entrenamiento

Mismo Double SQN, inicialización, orden de ejemplos, alternancia A/B y Adam. En cada variante se comprobó la identidad de targets y recompensas contra el loader en cada paso. CE y TD son medias de todos los pasos; las dos normas por pérdida corresponden al cuerpo compartido del encoder y se muestrearon en pasos 1, 8, 16, 24 y 32. Son diagnósticos del inicio del entrenamiento. La mejora en calidad y desajuste se medirá en #54.

| name | updates | CE_media | TD_media | grad_total_max | grad_CE_enc_media | grad_TD_enc_media | Q_media |
|---|---|---|---|---|---|---|---|
| B | 32 | 10.9001 | 3.5893 | 2.1621 | 0.3050 | 0.6038 | 0.0067 |
| relative_clipped_5pct | 32 | 10.8994 | 3.3451 | 2.0949 | 0.3042 | 0.5816 | 0.0067 |
| relative_clipped_15pct | 32 | 10.8982 | 2.8937 | 1.9643 | 0.3022 | 0.5388 | 0.0067 |
| symmetric_ratio_5pct | 32 | 10.8995 | 3.3479 | 2.0961 | 0.3041 | 0.5817 | 0.0067 |
| symmetric_ratio_15pct | 32 | 10.8983 | 2.9062 | 1.9691 | 0.3020 | 0.5396 | 0.0067 |

![Curvas de estabilidad](curves.png)

## Ejecución posterior de #54

Una corrida por fila, con el Top-10 original y selección por nDCG@10 en validación. Presupuesto por configuración: 768 actualizaciones (389 en A y 379 en B). Las corridas se inicializan desde cero, incluida la referencia compartida B. El checkpoint elegido puede ser de una época previa.

Desde la raíz del repo, con directorios nuevos:

```bash
.venv/bin/python -m src.models.sqn.train --n-users 1000 --n-val-users 1000 --max-epochs 6 --limit 65536 --gamma 0.5 --double-q swap --run-dir data/processed/runs/f54/B
.venv/bin/python -m src.models.sqn.train --n-users 1000 --n-val-users 1000 --max-epochs 6 --limit 65536 --gamma 0.5 --double-q swap --run-dir data/processed/runs/f54/relative_clipped_5pct --reward-config reports/f54_calibration/rewards/relative_clipped_5pct.yaml
.venv/bin/python -m src.models.sqn.train --n-users 1000 --n-val-users 1000 --max-epochs 6 --limit 65536 --gamma 0.5 --double-q swap --run-dir data/processed/runs/f54/relative_clipped_15pct --reward-config reports/f54_calibration/rewards/relative_clipped_15pct.yaml
.venv/bin/python -m src.models.sqn.train --n-users 1000 --n-val-users 1000 --max-epochs 6 --limit 65536 --gamma 0.5 --double-q swap --run-dir data/processed/runs/f54/symmetric_ratio_5pct --reward-config reports/f54_calibration/rewards/symmetric_ratio_5pct.yaml
.venv/bin/python -m src.models.sqn.train --n-users 1000 --n-val-users 1000 --max-epochs 6 --limit 65536 --gamma 0.5 --double-q swap --run-dir data/processed/runs/f54/symmetric_ratio_15pct --reward-config reports/f54_calibration/rewards/symmetric_ratio_15pct.yaml
```

Validar que cada directorio sea nuevo, especialmente el control B histórico. La identidad de los datos, usuarios y transiciones y los parámetros se publican en [el manifiesto](manifest.json). α multiplica el costo inmediato; γ=0,5 descuenta el valor futuro, el término TD tiene peso 1 y el re-ranking usa λ=0 en la comparación inicial.

## Reproducir la calibración

Con los artefactos temporales del mismo split, elegir un directorio nuevo:

```bash
.venv/bin/python -m src.report.profile_reward_calibration --device mps --output /tmp/f9-replica
.venv/bin/python -m src.report.profile_reward_scale_report /tmp/f9-replica
```
