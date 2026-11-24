# SAC de Xin: implementación y ejecución (#124)

SAC significa Self-Supervised Actor-Critic de Xin et al. (2020). Se conserva SQN como método
independiente. La variante reutiliza sus dos cabezas sobre SASRec y las dos copias de Double Q;
el módulo nuevo es `src/models/sac/`. [Fuentes contrastadas](research/sac_xin_investigacion.md).

## Arquitectura y pérdida verificadas

En cada paso se elige con moneda reproducible una copia que aprende y otra que evalúa el objetivo
TD sin gradientes. El encoder se comparte entre cabeza supervisada y Q dentro de cada copia.
CE y Q de la acción provienen de la misma pasada sobre el estado actual.

```text
Primeras N actualizaciones completadas: CE media + peso_TD * MSE_TD
Después: media_por_ejemplo(detach(Q(s,a)) * CE(s,a)) + peso_TD * MSE_TD
Inferencia: cabeza supervisada de la copia a, con las mismas exclusiones de SQN
```

Las pruebas verifican que el actor no actualiza q_head a través del peso, que TD sigue actualizando
q_head y el encoder, que la otra copia no cambia en ese paso y que modificar Q no cambia los scores
de inferencia. El warm-up coincide bit a bit con actualizaciones SQN bajo los mismos pesos, batches,
moneda y RNG de dropout. La ruta escalar original de SQN conserva su cálculo; SAC solicita CE por
ejemplo solo en la fase ponderada. No se elimina ni sustituye SQN.

Decisiones de integración: [ADR-012](decisions/ADR-012-sac-xin.md). Se usa Q crudo con gradiente
detenido, sin recortes, desplazamientos o normalización implícitos. `negative_q=allow` registra los
pesos negativos; `error` los rechaza. Esta última opción no transforma los pesos. Ambos métodos
conservan la MSE completa local y peso TD=1 por defecto. Adam continúa entre fases. Estas dos
convenciones difieren de los scripts TF/TRFL y se declaran como adaptaciones al protocolo local.

## Entrenar y validar el entorno

Los datos deben estar preparados según [data_layer.md](data_layer.md). No ejecutar `make all`.

```bash
# Dry run real: 80 usuarios train, 80 val, 2048 ejemplos/época, 2 épocas, warm-up=16.
.venv/bin/python -m src.models.sac.train --dry-run --device mps --run-dir data/processed/runs/sac_smoke/val/mi_SAC_B

# CPU o CUDA: sustituir --device. auto detecta CUDA/MPS/CPU.
# Configuración inicial para preparar el piloto; T y presupuesto todavía deben congelarse.
.venv/bin/python -m src.models.sac.train --config config/sac.yaml --device auto --run-dir data/processed/runs/temporal/val/SAC_B_seed42

# Evaluación sobre la cohorte completa, separada del directorio de entrenamiento.
.venv/bin/python -m src.models.sac.train --evaluate-run data/processed/runs/temporal/val/SAC_B_seed42 --cut val --run-dir data/processed/runs/temporal/val/SAC_B_seed42_eval
```

El directorio de salida debe estar vacío: tanto CLI como API de entrenamiento rechazan una corrida
existente. La configuración inicial hereda arquitectura, reward B y presupuesto SQN de config/data.yaml.
`--gamma`, `--warmup-updates`, `--n-users`, `--n-val-users`, `--limit`, `--max-epochs`, `--batch-size`,
`--lr`, `--seed` y `--selection-start-update` permiten fijar una corrida explícita. No seleccionar
parámetros usando test. `--cut test` requiere un checkpoint; nunca entrena.

Las listas completas se pueden consumir con `src.report.final_metrics`, que admite modelos nuevos
por sus listas guardadas. Para reportes por nombre de carpeta, pasar el nombre real con `--models`.
El re-ranking usa directamente el contrato supervisado existente de `candidate_pools`/`MedianReranker`.
La prueba del dry run verifica lambda cero y una lista válida con lambda 0.1; eso no selecciona lambda.

## Fases, checkpoints y trazabilidad

- N cuenta pasos de optimizador completados, no épocas, intentos ni pasos por red. La llamada N+1
  usa SAC. Los contadores registran ambas fases y ambas copias; no se reinician entre épocas.
- `selection_start_update` vale N+1 por defecto en SAC y no puede ser anterior. La validación puede
  registrar épocas de warm-up, pero no seleccionarlas ni gastar paciencia de parada temprana.
- `warmup.pt` guarda pesos al terminar el paso N, si N>0. `model.pt` guarda el mejor nDCG elegible,
  posterior a al menos una actualización ponderada. Sus contadores se guardan aparte de los del final.
- Si el presupuesto termina sin checkpoint elegible, la corrida tiene estado `incomplete_selection`;
  no produce Top-K ni permite recarga como SAC entrenado. La CLI termina con error explícito.
- `config.json`, `history.json`, `topk.parquet` y `per_user.parquet` conservan el contrato existente.
  La CLI añade `provenance.json` (hashes del código, argumentos y entorno) y
  `sqn_reference_integrity.json` (hashes de los artefactos SQN antes/después).
- Los checkpoints permiten inferencia. No implementan resume exacto de entrenamiento: no se guardan
  todos los estados Adam/RNG/cargador. No intentar continuar una corrida llamando fit sobre su salida.

## Interpretar los logs

El monitor registra CE cruda, actor ponderado, TD crudo/ponderado, Q, pesos, fracción negativa,
gradientes y fase. Las ventanas no mezclan fases y conservan la última ventana parcial. Las curvas
del total cambian de escala al activar Q; una caída del total no demuestra mejora de recomendación.
Los cuantiles de una ventana promedian los cuantiles por batch, no son un cuantil global del dataset.

Evidencia generada de los dry runs:

- [Transición corta](../reports/sac_dry_run.md), [JSON](../reports/sac_dry_run.json).
- [Warm-up de 1000 pasos](../reports/sac_dry_run_warmup1000.md), [JSON](../reports/sac_dry_run_warmup1000.json).

Para reproducir el segundo y regenerar los reportes (usar salidas nuevas si ya existen):

```bash
.venv/bin/python -m src.models.sac.train --dry-run --device mps --limit 16384 --max-epochs 3 --warmup-updates 1000 --log-every 256 --run-dir data/processed/runs/sac_smoke/val/SAC_B_mps_warmup1000_seed42_final
.venv/bin/python -m src.report.sac_dry_run --run-dir data/processed/runs/sac_smoke/val/SAC_B_mps_seed42_final
.venv/bin/python -m src.report.sac_dry_run --run-dir data/processed/runs/sac_smoke/val/SAC_B_mps_warmup1000_seed42_final --output reports/sac_dry_run_warmup1000.md
```

## Qué habilita y qué sigue pendiente

Carlos puede verificar el entorno y preparar #125 con esta implementación. Antes de una comparación
SQN/SAC, fijar la misma recompensa, gamma, datos, muestras, semillas, presupuesto y ventana de selección.
Para el control SQN se puede usar `sqn_train_config(cfg, selection_start_update=N+1)`; sin esa opción,
SQN conserva su selección histórica. Contar y reportar actualizaciones por copia además del total.

La implementación inicial funciona con B mientras Diego prepara #49/#50. La señal anti-sesgo y el
control de rango/escala #56/#57 siguen pendientes; después corresponde el piloto #54 y selección #64.
SAC consumirá la misma interfaz de reward de SQN, no otra fórmula de mitigación. Si cambia el signo
de reward/Q, acordar explícitamente su tratamiento antes de la comparación. El control supervisado
ponderado #127 también sigue por implementar tras definir esa interfaz/señal; #121 lo entrena.

GRU-CE (#126) y la frontera de re-ranking (#123) pueden entrenarse/evaluarse ya. La comparación SAC
completa, semillas, selección y evaluación final todavía no están realizadas. Los dry runs no miden
robustez ni prueban que SAC mitigue el sesgo.
