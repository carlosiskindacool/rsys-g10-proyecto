# Dry run de SAC-Xin (#124)

Generado por `python -m src.report.sac_dry_run`. Prueba funcional en validation; no es una comparación final ni evidencia de mitigación.

Corrida: `data/processed/runs/sac_smoke/val/SAC_B_mps_warmup1000_seed42_final`. Dispositivo: `mps`. Seed: 42.
Arquitectura: {'n_items': 56512, 'window': 50, 'd': 64, 'heads': 2, 'layers': 2, 'dropout': 0.2}. Parámetros entre ambas redes: 14786816.
Train: 80 usuarios, límite 16384 ejemplos por época, batch 32; validation: 80 usuarios.
Reward: {'discover': 1.0, 'relisten': 2.0}; gamma=0.5; warm-up=1000; estado=ok; tiempo trainer=49.66 s.

## Comportamiento observado

| Fase | Actualizaciones | CE inicial → final | Actor inicial → final | TD inicial → final | Q negativos promedio |
|---|---:|---:|---:|---:|---:|
| sqn | 1000 | 10.9276 → 9.5538 | 10.9276 → 9.5538 | 3.6735 → 2.1528 | 32.37% |
| sac | 536 | 9.4829 → 9.4875 | 4.9321 → 9.7261 | 2.7888 → 2.9503 | 11.89% |

Estado final de actualizaciones: `{'completed_updates': 1536, 'warmup_updates': 1000, 'last_phase': 'sac', 'next_phase': 'sac', 'updates_by_phase_and_network': {'sqn': {'a': 503, 'b': 497}, 'sac': {'a': 275, 'b': 261}}, 'weighted_updates': 536}`.
Checkpoint elegido: época 1 (índice desde 0), nDCG@10=0.011662; estado del checkpoint: `{'completed_updates': 1024, 'warmup_updates': 1000, 'last_phase': 'sac', 'next_phase': 'sac', 'updates_by_phase_and_network': {'sqn': {'a': 503, 'b': 497}, 'sac': {'a': 12, 'b': 12}}, 'weighted_updates': 24}`.

Las pérdidas cambian de escala al activar Q: una caída del total no demuestra mejora de recomendación. Los Q negativos se conservan y registran; no se aplicaron recortes, normalización ni desplazamientos. La recompensa de estas transiciones es fija y no evalúa una política nueva.

![Pérdidas y signo de Q](figures/sac_dry_run_warmup1000.png)

## Verificaciones sobre el checkpoint

- architecture: `SASRec shared encoder + supervised head + linear Q, two alternating copies`
- parameters: `14786816`
- same_architecture_as_sqn_reference: `True`
- supervised_inference_unchanged_by_q: `True`
- checkpoint_reload_same_topk: `True`
- lambda_zero_same_pool_topk: `True`
- reranking_fixed_k_unique_unseen: `True`
- verified_users: `80`
- checkpoint_sha256: `d6cba94d3145a55789d7313abef63df3cf4a49b1eef9a0466efc070cceb5da8f`
- warmup_sha256: `287cd1e99bd7dfdf3dcc597faddc49caccaa0825ab1734d8b9edbe21e49b8808`
- Checkpoint/config/history del SQN de referencia: hashes sin cambios antes y después del entrenamiento.

## Alcance

La corrida cruzó ambas fases y el crítico recibió gradientes en ellas. Las métricas de esta muestra y presupuesto no son comparables con las corridas finales de SASRec/SQN. No se probó aún una recompensa anti-sesgo ni robustez entre semillas. El warm-up y presupuesto de este dry run no están seleccionados como hiperparámetros finales; tampoco lo está T=1000 de la configuración inicial. La recarga verifica inferencia, no resume exacto del optimizador.

Detalle y hashes de entradas: `sac_dry_run_warmup1000.json`. Regenerar con:

```bash
.venv/bin/python -m src.report.sac_dry_run --run-dir data/processed/runs/sac_smoke/val/SAC_B_mps_warmup1000_seed42_final
```
