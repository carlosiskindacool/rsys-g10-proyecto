# rsys-g10-proyecto

Proyecto final IIC3633 Sistemas Recomendadores — **sesgo de popularidad en recomendación musical**.

Estudiamos cuánto empujan los recomendadores a los usuarios hacia ítems más populares de los que
ya escuchan, midiendo calidad y sesgo al mismo tiempo. El enfoque de medición sigue a
Lesota et al. (2021); la mitigación que proponemos para el Midterm parte del esquema SQN de
Xin et al. (2020).

## Dataset

**Music4All-Onion** (Moscati et al., CIKM 2022) — [Zenodo 6609677](https://zenodo.org/records/6609677),
CC BY 4.0, descarga directa.

| | |
|---|---|
| Usuarios | 119.140 |
| Tracks | 56.512 |
| Interacciones (pares únicos user-track) | 50.016.042 |
| Escuchas totales | 252.984.396 |
| `count` por par | sí, explícito (no inferido) |
| Timestamp por escucha | sí, al segundo |

Se usan 3 archivos (~2,8 GB comprimidos): `userid_trackid_count.tsv.bz2`,
`userid_trackid_timestamp.tsv.bz2` y `id_genres_tf-idf.tsv.bz2` (este último disponible pero sin
usar en H1).

## Cómo correrlo

`data/` no se versiona: cada integrante construye sus datos localmente.

**Para trabajar en el proyecto** (Midterm en adelante):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
make sequences    # descarga si falta (2,6 GB, md5) + tablas globales + secuencias temporales (~6 min, 1,7 GB)
make temporal-split  # split temporal train/val/test (F1.5, ~20 s)
make test         # la primera vez construye también el split de H1
```

Al terminar, `content_md5` en `data/processed/sequences/info.json` debe ser
`ed1710192c25665e201b66fea306a614`. Si da otro valor, avisa al equipo.

**Para reproducir H1** (regenera los reportes entregados; normalmente no hace falta):

```bash
make all          # descarga + md5 -> tablas -> split -> auditoría -> baselines -> reportes
```

`run_h1.py` es el punto de entrada único y reproduce todo H1 con `seed=42`:

```bash
.venv/bin/python run_h1.py                 # pipeline completo
.venv/bin/python run_h1.py --skip-rl       # sin el barrido de 253M eventos (~12 min)
.venv/bin/python run_h1.py --seed 7 --k 20
```

Tiempos de referencia (MacBook, 16 GB): tablas globales 75 s · split 60 s · matriz ítem-ítem
~160 s por configuración (se cachea) · barrido de eventos ~12 min.

## Reportes

| Archivo | Contenido |
|---|---|
| [reports/data_analysis.md](reports/data_analysis.md) | auditoría del dataset, EDA, decisiones y limitaciones |
| [reports/h1_results.md](reports/h1_results.md) | Random / MostPopular / ItemKNN: calidad y sesgo |
| [reports/rl_feasibility.md](reports/rl_feasibility.md) | ¿permiten los datos un modelo secuencial tipo SQN? Ojo: supone que el archivo de eventos viene agrupado por usuario, y no es así (discrepancia D8 en `planning/project_plan.yaml`) |
| [reports/exposure.md](reports/exposure.md) | APLT@10, Coverage@10 y Gini@10 de todas las listas Top-K persistidas (F4.1, F4.2). Se genera con `python -m src.report.exposure` |
| [reports/significance.md](reports/significance.md) | F4.4: diferencias pareadas por usuario entre modelos, con IC 95 % (bootstrap) y Wilcoxon. Se genera con `python -m src.report.significance` |
| [reports/h1_draft.md](reports/h1_draft.md) | borrador editable del informe H1 |
| [reports/sessions.md](reports/sessions.md) | F1.4: huecos entre escuchas y por qué no se usan sesiones |
| [reports/baselines_temporal.md](reports/baselines_temporal.md) | F3.3: baselines bajo el split temporal (ADR-007) |
| [reports/sasrec_cost.md](reports/sasrec_cost.md) | F5.2: costo de SASRec (`python -m src.report.sequential_cost`), memoria del store y decisión de candidatos |
| [reports/sasrec_hparams.md](reports/sasrec_hparams.md) | F5.3: búsqueda de hiperparámetros de SASRec en val y comparación con MostPopular / ItemKNN (`python -m src.report.sasrec_hparams`) |
| [reports/sasrec_eval.md](reports/sasrec_eval.md) | F5.4: SASRec con los 115.779 usuarios (val y test) frente a los baselines; curvas de entrenamiento (`python -m src.report.sasrec_eval`, figuras con `sasrec_curves`) |
| [reports/stratified.md](reports/stratified.md) | F13.1: grupos de usuario controlando el largo del historial |
| [reports/sqn_stability.md](reports/sqn_stability.md) | F6.4: curvas de estabilidad de SQN (Q, error TD, L_s / L_Q, gradientes) y candidatas de recompensa; F6.4.1: placebo de recompensa y SASRec con otra semilla para atribuir el cambio del Top-K (`python -m src.report.sqn_stability`, ~2 h, reanudable) |
| [reports/sqn_td_variants.md](reports/sqn_td_variants.md) | Variantes del objetivo TD de SQN (copia sincronizada de F6.2, dos redes alternadas como en Xin et al. 2020 y max restringido al top-10 supervisado) y ruido de semilla con 5 semillas de SASRec y 3 placebos (`python -m src.report.sqn_td_variants`, reanudable; `--variants` entrena solo esas sin reporte) |
| [reports/sqn_stability_paper.md](reports/sqn_stability_paper.md) | F6.4 rehecho con el Double Q del paper (ADR-008): candidatas de recompensa A–E y placebos con 1.000 usuarios y 10 épocas (`python -m src.report.sqn_stability --double-q swap`, ~2 h, reanudable) |
| [reports/sqn_eval.md](reports/sqn_eval.md) | F6.3: SQN final (Double Q del paper, descubrir 1 / re-escucha 2, γ 0,5) frente a SASRec en val y test con los 115.779 usuarios: estabilidad de Q, métricas, diferencia pareada y terciles (`python -m src.report.sqn_eval`; reutiliza el checkpoint versionado) |
| [reports/niche_eval.md](reports/niche_eval.md) | Propuesta ADR-009: acierto por grupo de popularidad (head/middle/tail) y nDCG@10 con pesos por propensión (IPS), desde las listas persistidas (`python -m src.report.niche_eval`, ~30 s) |
| [reports/entrega_2/midterm.tex](reports/entrega_2/midterm.tex) | Borrador del informe Midterm (H2). Las cifras y tablas salen de `python -m src.report.midterm` (escribe `reports/entrega_2/generado/`); compilar con `tectonic midterm.tex` desde `reports/entrega_2/` |
| [docs/sqn_arquitectura.html](docs/sqn_arquitectura.html) | Explicación visual de la arquitectura del SQN, el objetivo TD y sus variantes, con los resultados (abrir en el navegador) |
| `reports/figures/` | figuras (`fig1`…`fig18`; `fig6`–`fig9` son del split temporal, `fig10`–`fig11` del entrenamiento de SASRec, `fig12`–`fig15` de la estabilidad de SQN, `fig16` de la atribución recompensa vs ruido, `fig17` de las variantes del objetivo TD, `fig18` del SQN final; el sufijo `_paper` es F6.4 rehecho con ADR-008) |

Todos se **generan desde el código**: no se editan a mano. Si una cifra cambia, se vuelve a correr.

## Capa de datos

```python
from src.data import load_dataset
d = load_dataset(seed=42)

d.train, d.test            # pares (user_idx, item_idx, play_count)
d.users, d.items           # items trae popularity, log_popularity, pop_rank, pop_percentile, item_group
d.user_profiles            # mainstreaminess + grupo niche/middle/mainstream (solo train)
d.train_csr                # scipy CSR (n_users x n_items), binaria
d.eval_user_idx            # usuarios evaluables
d.user_to_idx, d.item_to_idx, d.idx_to_user, d.idx_to_item
```

Reglas que sostiene esta capa:

- **`dataset -> split -> popularity(train)`**, nunca al revés. Ninguna estadística de popularidad,
  ni los perfiles, ni los terciles de usuario tocan test.
- `data/raw/` es inmutable y está verificado por md5; `data/processed/` se regenera solo cuando
  cambia la configuración (huella en `build_info.json` / `meta.json`).
- `user_idx` e `item_idx` son estables entre seeds (orden por id original).
- Toda decisión ambigua vive en [config/data.yaml](config/data.yaml), no en el código.

Si vas a implementar un modelo, la guía completa está en [`docs/data_layer.md`](docs/data_layer.md).

### Secuencias temporales (F1.1)

```python
from src.data.temporal import load_sequences
ev = load_sequences(users=[0, 1, 2])   # o sin `users` para todas (253M filas: no en un laptop)

ev.columns   # user_idx, item_idx, ts (segundos epoch), is_first_listen
```

Ordenadas por usuario y cronológicamente. Aplican [ADR-005](docs/decisions/ADR-005-timestamps.md)
(se excluye el usuario con timestamps de 1970; empates por orden de aparición en el archivo) y
[ADR-002](docs/decisions/ADR-002-re-escuchas.md) (`is_first_listen` marca la primera escucha de cada par).
Resumen por usuario en `data/processed/sequences/users.parquet`.

### Split temporal (F1.5)

```python
from src.data.temporal_split import load_temporal_split
train, val, test, bnd = load_temporal_split()

train   # pares (user_idx, item_idx, play_count) con las escuchas de la ventana de train
val     # descubrimientos de val  (user_idx, item_idx, ts)
test    # descubrimientos de test (user_idx, item_idx, ts)
bnd     # por usuario: n_train/n_val/n_test y train_end/val_end, para cortar sus secuencias

from src.data.temporal_split import load_temporal_popularity
pop, prof = load_temporal_popularity()   # F1.6: P(i), grupos y perfiles, solo con el train temporal

from src.data.loader import load_temporal_dataset
d = load_temporal_dataset("val")         # F3.2: misma API que load_dataset, en un corte (ADR-007)
```

80/10/10 de los descubrimientos de cada usuario, en orden cronológico
([ADR-006](docs/decisions/ADR-006-split-temporal.md)). Para un modelo secuencial, los eventos de un usuario
en `load_sequences` con posición `< train_end` son train, `< val_end` val y el resto test.

## Evaluación final acordada (ADR-010)

```bash
.venv/bin/python -m src.report.final_metrics --cut val
```

Reevalúa las listas guardadas de los modelos disponibles sin reentrenar. Genera
`reports/final_metrics_val.md` y artefactos completos en `data/processed/runs/final_metrics/val/`:
magnitud individual y dirección del desajuste, nDCG/Recall y calidad regional, por grupo y
quintil fijo de historial, con bootstrap y restricciones de calidad. Descubre modelos nuevos
por sus listas/configuraciones, exige la misma cohorte y enumera pilotos omitidos.
En validation agrega las cuatro configuraciones de re-ranking del paper (`SASRec_rerank`, `SQN_rerank`,
`WeightedCE_rerank`, `SAC_Bias_rerank`), con el λ que eligió la frontera de cada modelo
(`reports/**/reranking_frontier_selection.csv`); si sus listas `lambda_<λ>/` no están en `data/`,
aparecen como omitidas.

La suite final es la opción temporal configurada; los generadores históricos usan compatibilidad
`legacy`. Para el resultado final se usa `--cut test`, con las decisiones ya fijadas en validation.
Definiciones, API y artefactos: [guía de evaluación final](docs/evaluacion_final.md).
Argumento y hallazgos: [hilo lógico](docs/hilo_logico_investigacion.md).

## Implementaciones listas para handoff

La guía [handoffs por persona](handoff/README.md) reúne el baseline GRU-CE adaptado,
la auditoría SQN y el re-ranking de mediana, sus comandos y límites.
Las verificaciones breves no sustituyen las corridas completas de sus issues.

## Frontera del re-ranking por mediana (F12.2)

```bash
.venv/bin/python -m src.rerank.run --model SASRec --config config/rerank_frontier.yaml
.venv/bin/python -m src.rerank.run --model SQN --config config/rerank_frontier.yaml
.venv/bin/python -m src.report.reranking_frontier
```

Recorre la grilla fija de λ de `config/rerank_frontier.yaml` sobre la cohorte completa de validation
(~10 min por modelo en CPU) y guarda listas en `data/processed/runs/rerank_frontier/val/`. El reporte
aplica el criterio de calidad frente a SASRec, elige λ por modelo y genera `reports/reranking.md`.
Detalles: [re-ranking por mediana](docs/reranking_mediana.md).

## Modelos y métricas

```python
from src.models import RandomRecommender, MostPopular, ItemKNN
from src.eval import evaluate, aggregate, aggregate_by_group

m = ItemKNN(topk=100, shrink=100.0).fit(d)
m.recommend(user_idx=0, k=10, exclude_seen=True)
per_user, recs = evaluate(m, d, k=10)
```

SASRec (F5) hereda la misma interfaz y se evalúa sobre el split temporal:

```python
from src.data.loader import load_temporal_dataset
from src.models.sequential import SASRecRecommender, SequenceStore, TransitionLoader, sample_users, train_config

d = load_temporal_dataset("val")
m = SASRecRecommender(train=train_config(d.cfg)).fit(d)    # entrena en val (F5.3); o checkpoint=...
m.set_history(d.history_csr)
per_user, recs = evaluate(m, d, k=10)

# F6.1: transiciones (s_t, a_t, s_{t+1}) para SQN: seq, target, exclude, next_seq, next_exclude, done, relistens
store = SequenceStore.load(d.cfg, users=sample_users(d.cfg))   # usuarios de entrenamiento
loader = TransitionLoader(store, window=50, batch_size=512)
```

SQN (F6.2) es SASRec más un cabezal Q; recomienda con la cabeza supervisada y se entrena con L_s + L_Q:

```python
from src.models.sqn import SQNRecommender, sqn_train_config

m = SQNRecommender(train=sqn_train_config(d.cfg), run_dir=run_dir).fit(d)   # γ, recompensa y objetivo TD: sequential.sqn
```

o por línea de comandos (guarda en `data/processed/runs/temporal/val/SQN/`; `--limit 2560 --max-epochs 1` para una
prueba corta):

```bash
.venv/bin/python -m src.models.sqn.train
```

El objetivo TD es el Double Q del paper ([ADR-008](docs/decisions/ADR-008-double-q-sqn.md)): dos redes que se
alternan con una moneda (Xin et al. 2020, Algoritmo 1), sin red target que se sincronice. Detalles:

- Recomienda la red `a`.
- Cada red recibe la mitad de las actualizaciones, así que `sqn_train_config` duplica las épocas y la paciencia
  de `sequential.train` (`sequential.sqn.train`).
- `double_q="target"` (la copia sincronizada de F6.2, `--double-q target` en la CLI) y `next_topk` quedan solo
  para reproducir F6.4 y `reports/sqn_td_variants.md`.

La recompensa y γ quedan fijados en F6.3: descubrir 1, re-escucha 2 y γ 0,5 (`sequential.sqn` en
`config/data.yaml`). El checkpoint versionado de `runs/temporal/val/SQN/` es ese modelo, entrenado con 10.000 usuarios;
`python -m src.report.sqn_eval` lo evalúa en val y test sin reentrenar. La búsqueda de recompensa, γ y `target_every`
(`python -m src.report.sqn_hparams`, ~1 h, reanudable, escribe `reports/sqn_hparams.md`) se corrió con la copia de
F6.2, antes de ADR-008. Elige por estabilidad de Q y por diferencias claras de nDCG@10 en val, no por décimas (ver
su docstring y la bitácora).

Todo entrenamiento de SQN guarda la instrumentación de estabilidad (F6.4) en `history.json -> monitor`: cada
`sequential.sqn.monitor.every` pasos, Q(s,a), Q_target(s', a*), error TD, L_s y L_Q por separado y normas de
gradiente; cada `probe_every` pasos, ‖∇L_s‖, ‖∇L_Q‖ y su coseno sobre el codificador compartido. No cambia el
entrenamiento. Para otro `step_loss` (F7, F9, F10), pasa un `StabilityMonitor` a `train_loop(..., monitor=)`;
lee `step_loss.terms` y `step_loss.aux` si existen.

- Calidad: **nDCG@10**, **Recall@10**. Ranking sobre todo el catálogo menos lo visto en train
  (*all-unrated-items*, sin muestreo de negativos).
- Sesgo: **%ΔMedian** (principal) y **ARP@10** (secundaria). Definiciones en `src/eval/bias.py`.

## Estructura

```
config/data.yaml          decisiones ambiguas, centralizadas
run_h1.py                 pipeline completo de H1
src/data/                 download, raw, build, split, loader, audit, sequences, temporal, temporal_split
src/models/               base, random_rec, most_popular, item_knn
src/models/sequential/    sasrec (red), recommender (adaptador), data (SequenceStore, TrainLoader, TransitionLoader), train (bucle)
src/models/sqn/           model (SQN = SASRec + cabezal Q), loss (td_loss, sqn_step_loss, SQNStep), data (RewardLoader), recommender, train (CLI), monitor (F6.4)
src/eval/                 accuracy, bias, exposure (F4.1–F4.2), niche (propuesta ADR-009), runner, persist (listas Top-K guardadas)
src/report/               h1_results, h1_draft, sessions, baselines_temporal, stratified, eda_temporal, sequential_cost, sasrec_hparams, sasrec_curves, sasrec_eval, sqn_hparams, sqn_stability, sqn_td_variants, sqn_eval, niche_eval, midterm
src/viz/                  estilo común de las figuras
tests/                    métricas validadas contra ejemplos a mano + integridad de datos
docs/data_layer.md        guía de la capa de datos para quien implemente modelos
docs/decisions/           decisiones del equipo (ADR) y bitácora de ajustes
docs/literature/          revisiones bibliográficas (p. ej. comparación de encoders)
planning/                 plan versionado (project_plan.yaml) y plan.py para el doble registro
AGENTS.md                 reglas para agentes de código (CLAUDE.md lo importa)
```

## Planificación

El plan de investigación completo (fases F0–F17) está en `docs/project_plan_master.docx` y su versión
seguible en `planning/project_plan.yaml`, espejada en las issues y en el GitHub Project
*RL Popularity Bias — Research Plan*. Cómo funciona: `planning/README.md`. Reglas para agentes: `AGENTS.md`.
Decisiones tomadas y bitácora: [`docs/decisions/README.md`](docs/decisions/README.md).

## Alcance de H1

Implementado: auditoría de datos, EDA, split reproducible, definición de popularidad, %ΔMedian,
ARP@10, Random, MostPopular, ItemKNN, nDCG/Recall, análisis por tercil de usuario.

**No implementado a propósito** (es la propuesta del Midterm): SQN, Q-learning, re-ranking,
cualquier mitigación. `reports/rl_feasibility.md` solo evalúa si los datos lo permitirían.

## Referencias

- Lesota et al. (2021). *Analyzing Item Popularity Bias of Music Recommender Systems: Are Different
  Genders Equally Affected?* RecSys '21.
- Xin et al. (2020). *Self-Supervised Reinforcement Learning for Recommender Systems.* SIGIR '20.
- Kang & McAuley (2018). *Self-Attentive Sequential Recommendation.* ICDM '18 (SASRec, el encoder elegido).
- Moscati et al. (2022). *Music4All-Onion — A Large-Scale Multi-faceted Content-Centric Music
  Recommendation Dataset.* CIKM '22.

Investigación previa a SAC (#124): [formulación, fuentes oficiales y plan de integración](docs/research/sac_xin_investigacion.md).
SAC ya está implementado y verificado; su comparación experimental sigue pendiente.
[Guía de entrenamiento/recarga](docs/sac_xin.md), [ADR-012](docs/decisions/ADR-012-sac-xin.md),
[dry run corto](reports/sac_dry_run.md) y [warm-up mayor](reports/sac_dry_run_warmup1000.md).

```bash
.venv/bin/python -m src.models.sac.train --dry-run --device auto
```

Usa un directorio nuevo por corrida. SQN se conserva independiente; SAC no sobrescribe sus resultados.

Prepiloto SAC con B ejecutado: [reporte](reports/sac_b_pilot.md), [guía y siguiente corrida](docs/sac_b_pilot.md), [ADR-013](docs/decisions/ADR-013-sac-b-pilot.md). SQN-B ya entrenado se conserva como referencia. El piloto no completa #125 ni incorpora mitigación.

Corrida completa SAC-B T384 finalizada: [resultados frente a SQN-B](reports/sac_b_full_comparison.md) y [guía de reproducción](docs/sac_b_full_training.md). Una semilla, solo validation; SAC no mejora el compromiso calidad–desajuste con B. Checkpoint SQN-B conservado.

Recompensas de mitigación: [dos candidatas y piloto de cinco configuraciones](docs/decisions/ADR-014-dos-candidatas-recompensa.md). El [control supervisado ponderado](docs/control_supervisado_ponderado.md) pondera CE con la recompensa inmediata, sin Q ni bootstrap; implementación #127 y entrenamiento #121.

Control supervisado ponderado (#127) implementado en `src/models/weighted_ce/`: SASRec sin cabeza Q ni TD, con
CE por ejemplo ponderada por `r / mean(r)` del batch. La transformación vive en `config/weighted_ce.yaml`
(recompensa negativa o suma cero detienen la corrida). Sin `--reward-config` usa B. Usa un directorio nuevo por corrida:
El experimento de #121 se documenta en el [reporte del control ponderado](reports/f121/README.md).
La comparación SAC frente a SQN con la recortada (#125) está en el [reporte de SAC](reports/sac_comparison.md); se regenera con `python -m src.report.sac_comparison`.

```bash
.venv/bin/python -m src.models.weighted_ce.train --dry-run --device auto
.venv/bin/python -m src.models.weighted_ce.train --reward-config reports/f54_calibration/rewards/relative_clipped_15pct.yaml --run-dir <run>
.venv/bin/python -m src.models.weighted_ce.train --evaluate-run <run> --cut val --run-dir <evaluación>
```

Exploración preliminar de recompensas: [fórmulas, fuentes y limitaciones](docs/research/recompensas_preliminar.md) y [diagnóstico de train reproducible](reports/reward_candidates_exploration.md). No es un resultado de mitigación ni reemplaza la integración/piloto de #50/#54. Reproducir: `.venv/bin/python -m src.report.reward_candidates_explore`.

Recompensas por canción en SQN y SAC: [decisión, configuraciones y comandos](docs/decisions/ADR-015-recompensa-por-cancion.md).
Configuración SQN-Bias congelada para los controles (#64): [ADR-016](docs/decisions/ADR-016-configuracion-sqn-bias-controles.md). Evaluar otro caso a presupuesto completo: `python -m src.report.sqn_full_reward --case <caso> --run-dir <dir> --out <reporte>`.

[Descargar los Top-10 de SAC-B y WeightedCE](https://github.com/carlosiskindacool/rsys-g10-proyecto/releases/tag/top10-val-sac-b-weightedce-seed42). El ZIP incluye `topk.parquet` y `config.json` en las carpetas `SAC-B/` y `WeightedCE/`. Son las listas de los mismos 115.779 usuarios de validación antes del reordenamiento (semilla 42). La publicación incluye la suma SHA-256 para verificar la descarga.

Control de γ (#120): [avance en validación](reports/f120/README.md) y [descarga del checkpoint y listas de γ = 0,5](https://github.com/carlosiskindacool/rsys-g10-proyecto/releases/tag/f120-gamma05-seed42). La comparación pareada se ejecuta con `python -m src.report.f120_gamma --gamma05-eval data/processed/runs/f54_full/evaluation`.

[Calibración SQN y cinco comandos para #54](reports/f54_calibration/README.md). Los YAML de cada variante se cargan directamente con `--reward-config`.

[Piloto de cinco recompensas SQN (#54)](reports/reward_study.md): resultados globales y por grupo, bootstrap, costos y huellas de checkpoints.

[Estabilidad, recompensa y ruido (#45)](reports/stability_summary.md): pérdidas, escala de Q y gradientes de SQN-B, nDCG por separado, piloto de #54 y placebo frente a semillas, sin entrenar (`python -m src.report.stability_summary`; requiere las corridas `SQN` y `SASRec` de `data/processed/runs/temporal/val`).
