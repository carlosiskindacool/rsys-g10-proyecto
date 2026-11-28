# Seguimiento del piloto de recompensas a presupuesto completo

El piloto #54 dejó a SQN-B y a las cuatro variantes por debajo de la tolerancia acordada frente a SASRec. La recortada fuerte mejoró el nDCG y redujo el desajuste frente al control pequeño en los tres grupos. Elias autorizó entrenar esa variante desde cero con el presupuesto histórico de SQN-B para comprobar si el efecto se conserva. Esta decisión posterior al piloto incorpora una comparación exploratoria de una sola semilla a la evidencia para #64.

## Entrenamiento

Se utilizan los mismos 10.000 usuarios de entrenamiento, todas sus transiciones y los mismos 5.000 usuarios para seleccionar el checkpoint por nDCG@10. Se conservan la semilla 42, el tamaño de lote 512, Adam con tasa 0,001, el máximo de 20 épocas y paciencia de 6. SQN mantiene las dos redes intercambiables y γ = 0,5. El único cambio configurado es la recompensa. El nombre «15%» corresponde a la atenuación media calibrada en el piloto de entrenamiento. El valor de α permanece en 0,328683.

```bash
.venv/bin/python -u -m src.models.sqn.train \
  --reward-config reports/f54_calibration/rewards/relative_clipped_15pct.yaml \
  --run-dir data/processed/runs/f54_full/relative_clipped_15pct \
  --n-users 10000 --n-val-users 5000 --max-epochs 20 --gamma 0.5 --double-q swap
.venv/bin/python -m src.report.sqn_full_reward
```

## Cómo leer el resultado

La cohorte principal son los 115.779 usuarios de validación. Para cada usuario se calcula la diferencia absoluta porcentual entre la mediana de popularidad de sus 10 recomendaciones y la mediana de su historial de entrenamiento. La mediana entre usuarios resume el desajuste. Un descenso frente a SQN-B indica mejor calibración al historial en esa cohorte. El signo de la diferencia original indica si la lista tiende hacia canciones más o menos populares.

Se informan nDCG@10 y Recall@10 junto con el desajuste global y por grupo. El criterio de calidad de ADR-010 admite una caída relativa de nDCG de hasta 5% frente a SASRec, tanto globalmente como en niche, middle y mainstream. La comparación con SQN-B aísla el cambio de recompensa dentro de esta configuración. Los intervalos pareados al 95% miden incertidumbre entre usuarios de validación. La robustez entre entrenamientos requiere réplicas con otras semillas.
