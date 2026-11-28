# Dry run de SAC-Xin (#124)

Generado por `python -m src.report.sac_dry_run`. Prueba funcional en validation; no es una comparación final ni evidencia de mitigación.

Corrida: `data/processed/runs/sac_smoke/val/SAC_B_mps_seed42_final`. Dispositivo: `mps`. Seed: 42.
Arquitectura: {'n_items': 56512, 'window': 50, 'd': 64, 'heads': 2, 'layers': 2, 'dropout': 0.2}. Parámetros entre ambas redes: 14786816.
Train: 80 usuarios, límite 2048 ejemplos por época, batch 32; validation: 80 usuarios.
Reward: {'discover': 1.0, 'relisten': 2.0}; gamma=0.5; warm-up=16; estado=ok; tiempo trainer=4.71 s.

## Comportamiento observado

| Fase | Actualizaciones | CE inicial → final | Actor inicial → final | TD inicial → final | Q negativos promedio |
|---|---:|---:|---:|---:|---:|
| sqn | 16 | 10.9276 → 10.9753 | 10.9276 → 10.9753 | 3.6735 → 3.7279 | 47.07% |
| sac | 112 | 10.9048 → 10.8380 | 0.3284 → 0.3179 | 3.5458 → 2.8587 | 47.18% |

Estado final de actualizaciones: `{'completed_updates': 128, 'warmup_updates': 16, 'last_phase': 'sac', 'next_phase': 'sac', 'updates_by_phase_and_network': {'sqn': {'a': 7, 'b': 9}, 'sac': {'a': 61, 'b': 51}}, 'weighted_updates': 112}`.
Checkpoint elegido: época 1 (índice desde 0), nDCG@10=0.001185; estado del checkpoint: `{'completed_updates': 128, 'warmup_updates': 16, 'last_phase': 'sac', 'next_phase': 'sac', 'updates_by_phase_and_network': {'sqn': {'a': 7, 'b': 9}, 'sac': {'a': 61, 'b': 51}}, 'weighted_updates': 112}`.

Las pérdidas cambian de escala al activar Q: una caída del total no demuestra mejora de recomendación. Los Q negativos se conservan y registran; no se aplicaron recortes, normalización ni desplazamientos. La recompensa de estas transiciones es fija y no evalúa una política nueva.

![Pérdidas y signo de Q](figures/sac_dry_run.png)

## Verificaciones sobre el checkpoint

- architecture: `SASRec shared encoder + supervised head + linear Q, two alternating copies`
- parameters: `14786816`
- same_architecture_as_sqn_reference: `True`
- supervised_inference_unchanged_by_q: `True`
- checkpoint_reload_same_topk: `True`
- lambda_zero_same_pool_topk: `True`
- reranking_fixed_k_unique_unseen: `True`
- verified_users: `80`
- checkpoint_sha256: `34afe3a833083878eea3b94c4390fa73b1944f61aec85553ec98b93a897a6c72`
- warmup_sha256: `cb74e8f3ac14c26452c5b433352ad66dfc499f54bedacce89c5be7203627fc75`
- Checkpoint/config/history del SQN de referencia: hashes sin cambios antes y después del entrenamiento.

## Alcance

La corrida cruzó ambas fases y el crítico recibió gradientes en ellas. Las métricas de esta muestra y presupuesto no son comparables con las corridas finales de SASRec/SQN. No se probó aún una recompensa anti-sesgo ni robustez entre semillas. El warm-up y presupuesto de este dry run no están seleccionados como hiperparámetros finales; tampoco lo está T=1000 de la configuración inicial. La recarga verifica inferencia, no resume exacto del optimizador.

Detalle y hashes de entradas: `sac_dry_run.json`. Regenerar con:

```bash
.venv/bin/python -m src.report.sac_dry_run --run-dir data/processed/runs/sac_smoke/val/SAC_B_mps_seed42_final
```
