# Reproducción de la comparación de WeightedCE

Usar el split de validación y las listas de referencia declaradas en el [manifiesto](manifest.json). Para reproducir la corrida, partir de 84500b1 o de una revisión con el mismo código de entrenamiento.

```bash
python -m src.models.weighted_ce.train --device mps --seed 42 --batch-size 512 \
  --lr 0.001 --n-users 10000 --n-val-users 5000 --max-epochs 10 --patience 3 \
  --reward-config reports/f54_calibration/rewards/relative_clipped_15pct.yaml \
  --run-dir data/processed/runs/f121/relative_clipped_15pct_seed42

python -m src.models.weighted_ce.train --device mps --cut val \
  --evaluate-run data/processed/runs/f121/relative_clipped_15pct_seed42 \
  --run-dir data/processed/runs/f121/evaluation_relative_clipped_15pct_seed42

python -m src.report.weighted_ce_comparison
```

## Reordenamiento por mediana

El control usa el Top-100 de su propio ranking, la misma grilla de λ de #123 y la misma tolerancia de nDCG frente a SASRec en validación. La configuración cambia solo qué modelo se incluye en el reporte.

```bash
python -m src.rerank.run --model WeightedCE \
  --model-class src.models.weighted_ce.recommender:WeightedCERecommender \
  --checkpoint data/processed/runs/f121/relative_clipped_15pct_seed42 \
  --config reports/f121/rerank.yaml --output data/processed/runs/f121/rerank/WeightedCE \
  --report data/processed/runs/f121/rerank/run.md

python -m src.report.reranking_frontier --config reports/f121/rerank.yaml \
  --runs-dir data/processed/runs/f121/rerank --report-dir reports/f121
```

[Comparación principal](README.md)
