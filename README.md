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

## Reproducir los resultados del paper

Cada cifra, tabla y figura del paper final sale de código de este repositorio. La reproducción
tiene tres niveles, de menor a mayor costo. Ninguno usa el corte de test para elegir nada: todas
las decisiones (recompensa, checkpoint, λ) se tomaron en validación.

| Nivel | Qué reproduce | Necesita | Tiempo aprox. |
|---|---|---|---|
| 1 | Tablas y cifras del paper desde los reportes versionados | Solo el repositorio | 1 min |
| 2 | Las métricas, volviendo a puntuar las listas Top-10 de cada modelo | Dataset + listas publicadas | 30–60 min |
| 3 | Los modelos, entrenando desde cero | Dataset + GPU recomendada | Horas por modelo |

Requisitos: Python 3.12, macOS o Linux, 16 GB de RAM. Para descargar las listas publicadas, la
CLI [`gh`](https://cli.github.com/) (o descargarlas desde la página de *Releases*).

```bash
git clone https://github.com/carlosiskindacool/rsys-g10-proyecto.git
cd rsys-g10-proyecto
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Nivel 1: tablas y cifras desde los reportes

```bash
.venv/bin/python -m src.report.paper_results    # tablas y cifras -> reports/entrega_3/generado/
.venv/bin/python -m src.report.paper_figures    # figuras         -> reports/entrega_3/figuras/
.venv/bin/python -m pytest -q tests/test_paper_results.py
git diff --stat reports/entrega_3/generado
```

`paper_results` reúne los reportes de cada experimento y comprueba que SASRec y SQN-B tengan las
mismas métricas en los seis reportes que los incluyen. Los CSV regenerados deben coincidir con los
versionados; `git diff` puede mostrar diferencias solo en el último decimal (≈1e-14).
`paper_figures` reescribe los PDF y PNG versionados de `reports/entrega_3/figuras/`: los PDF cambian solo
en su fecha de creación y los PNG, en el suavizado del texto.

| En el paper | Archivo generado | Reporte de origen |
|---|---|---|
| Cuadro 5 (resultados en validación) | `generado/tabla_principal.tex`, `resultados_principales.csv` | `reports/final_metrics_val.md`, `reports/f54_full/`, `reports/f64_full/`, `reports/f120/`, `reports/f121/`, `reports/sac_comparison/`, `reports/sac_b_full_comparison*`, `reports/reranking_frontier*` |
| Cuadro 6 (desajuste por grupo) | `generado/tabla_grupos.tex`, `resultados_grupos.csv` | los mismos |
| Diferencias pareadas e intervalos (§7) | `generado/comparaciones_pareadas.csv`, `cifras.tex` | los mismos |
| Grupos × quintil de historial (§7.5) | `generado/resultados_quintiles.csv` | los mismos |
| Figura 1 (frontera del reordenamiento) | `figuras/fig_frontera.pdf` (`paper_figures`) | `reports/reranking_frontier_scopes.csv`, `reports/reranking_frontier_quality.csv`, `reports/reranking_frontier_selection.csv` |
| Cuadro 1 (dataset) | — | `docs/data_layer.md`, `reports/data_analysis.md` |
| Cuadro 2 (candidatas de recompensa) | — | `reports/sqn_stability_paper.md` |
| §6 (análisis de parámetros) | — | `reports/sasrec_hparams.md`, `reports/sqn_hparams.md`, `reports/reward_study.md` |

### Nivel 2: volver a puntuar las listas Top-10

Una lista es el Top-10 que un modelo recomendó a cada uno de los 115.779 usuarios de validación
(`topk.parquet` + `config.json`). Puntuarla calcula nDCG@10, Recall@10 y el desajuste |Δu| contra
el historial y los descubrimientos reales, sin volver a entrenar. Las métricas necesitan el dataset:

```bash
make sequences        # descarga Music4All-Onion (Zenodo 6609677, 2,6 GB, verifica md5) y arma las secuencias (~6 min)
make temporal-split   # partición temporal 80/10/10 por usuario (~20 s)
```

`content_md5` en `data/processed/sequences/info.json` debe ser `ed1710192c25665e201b66fea306a614`.

**2a. Listas que se generan con código.** Random, MostPopular e ItemKNN se ajustan con el tramo de
entrenamiento. SASRec y SQN-B se recargan desde sus checkpoints, que el repositorio versiona como
excepción en `.gitignore` (`data/processed/runs/temporal/val/{SASRec,SQN}/model.pt`). Todo, solo en
validación:

```bash
.venv/bin/python -m src.report.score_lists --generate                                   # ~2 min
.venv/bin/python -m src.rerank.run --model SASRec --config config/rerank_frontier.yaml   # ~9 min en CPU
.venv/bin/python -m src.rerank.run --model SQN --config config/rerank_frontier.yaml      # ~9 min en CPU
```

Los dos últimos reordenan el Top-100 de SASRec y de SQN-B con toda la grilla de λ y guardan las
listas en `data/processed/runs/rerank_frontier/val/`.

**2b. Listas publicadas.** Se descargan, se verifica su suma SHA-256 y se copian a la carpeta que
registran los manifiestos. Sin `gh`, cada archivo de una release también se descarga con
`curl -LO https://github.com/carlosiskindacool/rsys-g10-proyecto/releases/download/<tag>/<archivo>`.

```bash
mkdir -p /tmp/listas
# SAC-B y WeightedCE
gh release download top10-val-sac-b-weightedce-seed42 --pattern 'Top10_validacion_SAC-B_WeightedCE.zip*' --dir /tmp/listas
(cd /tmp/listas && shasum -a 256 -c Top10_validacion_SAC-B_WeightedCE.zip.sha256)
unzip -oq /tmp/listas/Top10_validacion_SAC-B_WeightedCE.zip -d /tmp/listas/top10
mkdir -p data/processed/runs/f121/evaluation_relative_clipped_15pct_seed42 \
         data/processed/runs/sac_b_full/T384_seed42/evaluation/SAC_B
cp /tmp/listas/top10/WeightedCE/* data/processed/runs/f121/evaluation_relative_clipped_15pct_seed42/
cp /tmp/listas/top10/SAC-B/*      data/processed/runs/sac_b_full/T384_seed42/evaluation/SAC_B/

# WeightedCE reordenado (λ = 0,05), Cuadro 5
mkdir -p data/processed/runs/f121/rerank/WeightedCE/lambda_0.05
gh release download top10-val-sac-b-weightedce-seed42 --pattern 'WeightedCE_reranking_lambda_0.05.zip*' --dir /tmp/listas
(cd /tmp/listas && shasum -a 256 -c WeightedCE_reranking_lambda_0.05.zip.sha256) &&
  unzip -nj /tmp/listas/WeightedCE_reranking_lambda_0.05.zip -d data/processed/runs/f121/rerank/WeightedCE/lambda_0.05

# SQN-Bias recortada (γ = 0,5): listas y checkpoint
gh release download f120-gamma05-seed42 --pattern 'f54_full_gamma05_seed42.tar.gz*' --dir /tmp/listas
(cd /tmp/listas && shasum -a 256 -c f54_full_gamma05_seed42.tar.gz.sha256)
tar -xkzf /tmp/listas/f54_full_gamma05_seed42.tar.gz        # -> data/processed/runs/f54_full/

# GRU-CE, SQN-Bias simétrica y SQN-Bias recortada con γ = 0 (paquete guardado en el historial de git)
git show 19e65ca:rsys_eval_results_carlos.zip > /tmp/listas/carlos.zip
echo "fa18b1225954e694cfcfd43c9ee0b9970688bc0c49777f00b7d7676c838ff138  /tmp/listas/carlos.zip" | shasum -a 256 -c
unzip -oq /tmp/listas/carlos.zip -d /tmp/listas/carlos
R=data/processed/runs
mkdir -p $R/temporal/val/GRU_CE_eval $R/f64_full/evaluation_symmetric_ratio_15pct $R/f120/evaluation/gamma0_relative_clipped_15pct
cp /tmp/listas/carlos/GRU-CE/*             $R/temporal/val/GRU_CE_eval/
cp /tmp/listas/carlos/SQN-Bias_simetrica/* $R/f64_full/evaluation_symmetric_ratio_15pct/
cp /tmp/listas/carlos/Recortada_gamma0/*   $R/f120/evaluation/gamma0_relative_clipped_15pct/
```

El paquete del historial también trae SASRec, SQN-B y la recortada: son las mismas listas que
producen 2a y la release de γ = 0,5.

**2c. Puntuar y comparar con el paper.**

```bash
.venv/bin/python -m src.report.score_lists
```

Puntúa la lista de cada fila del Cuadro 5 con la suite final y compara nDCG@10, Recall@10, |Δu| y
Δu globales, y nDCG@10 y |Δu| por grupo (Cuadro 6), con las cifras publicadas en
`reports/entrega_3/generado/`. Imprime una tabla con el estado de cada fila: `coincide`, `difiere` o
`falta` (lista ausente). Las cifras de Random, MostPopular, ItemKNN y GRU-CE se publican con cuatro
decimales; las demás coinciden exactas. Termina con código 1 si alguna fila difiere. No escribe
archivos versionados.

Para recalcular también los intervalos bootstrap pareados por usuario frente a SASRec (sobrescribe
`reports/final_metrics_val.md`; `git diff` muestra si cambió alguna cifra):

```bash
.venv/bin/python -m src.report.final_metrics --cut val    # ~4 min
```

Las listas regeneradas tienen el mismo contenido que las originales, pero su SHA-256 puede diferir:
el Parquet guarda la versión de pandas y pyarrow. Para compararlas, usar
`pd.read_parquet(a).equals(pd.read_parquet(b))`.

Quedan pendientes de publicación las listas de SAC-Bias sin reordenar y con λ = 0,1.
Hasta entonces, esas dos filas del Cuadro 5 se reproducen con el nivel 1 y
`score_lists` las marca como `falta`. Los reportes de cada experimento (`sqn_full_reward`,
`f120_gamma`, `weighted_ce_comparison`, `sac_comparison`, `sac_b_full_compare`) necesitan además las
carpetas de entrenamiento con sus checkpoints, que no se publican: corresponden al nivel 3.

### Nivel 3: entrenar desde cero

Todas las corridas usan la semilla 42, 10.000 usuarios de entrenamiento y 5.000 de validación para
elegir la época. Entrena en una carpeta nueva: no sobrescribas los checkpoints versionados. Con la
misma semilla se reproduce el protocolo; en GPU (MPS/CUDA) los pesos pueden diferir levemente.

```bash
# SQN-B (recompensa B = 1 al descubrir, 2 con re-escucha)
.venv/bin/python -u -m src.models.sqn.train --run-dir <carpeta> \
  --n-users 10000 --n-val-users 5000 --max-epochs 20 --gamma 0.5 --double-q swap
# SQN-Bias recortada; para la simétrica, symmetric_ratio_15pct.yaml; para γ = 0, --gamma 0
.venv/bin/python -u -m src.models.sqn.train --run-dir <carpeta> \
  --reward-config reports/f54_calibration/rewards/relative_clipped_15pct.yaml \
  --n-users 10000 --n-val-users 5000 --max-epochs 20 --gamma 0.5 --double-q swap
# WeightedCE: entrenar y luego generar las listas de validación
.venv/bin/python -u -m src.models.weighted_ce.train --run-dir <carpeta> --seed 42 --batch-size 512 --lr 0.001 \
  --n-users 10000 --n-val-users 5000 --max-epochs 10 --patience 3 \
  --reward-config reports/f54_calibration/rewards/relative_clipped_15pct.yaml
.venv/bin/python -u -m src.models.weighted_ce.train --evaluate-run <carpeta> --cut val --run-dir <carpeta de listas>
```

SASRec, GRU-CE, SAC-B y SAC-Bias tienen su guía: [SASRec](reports/sasrec_eval.md),
[GRU-CE](docs/gru_ce_baseline.md), [SAC-B](docs/sac_b_full_training.md) y
[SAC-Bias](reports/sac_comparison.md).

Alcance: cada modelo tiene una sola semilla. Los intervalos son bootstrap pareado por usuario y
miden la variación entre usuarios, no entre entrenamientos.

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

[Descargar WeightedCE reordenado con λ = 0,05](https://github.com/carlosiskindacool/rsys-g10-proyecto/releases/download/top10-val-sac-b-weightedce-seed42/WeightedCE_reranking_lambda_0.05.zip) · [SHA-256](https://github.com/carlosiskindacool/rsys-g10-proyecto/releases/download/top10-val-sac-b-weightedce-seed42/WeightedCE_reranking_lambda_0.05.zip.sha256). Incluye `topk.parquet` y `config.json` para los 115.779 usuarios de validación. El paso 2b instala los archivos en la ruta que usa `score_lists`.

Control de γ (#120): [avance en validación](reports/f120/README.md) y [descarga del checkpoint y listas de γ = 0,5](https://github.com/carlosiskindacool/rsys-g10-proyecto/releases/tag/f120-gamma05-seed42). La comparación pareada se ejecuta con `python -m src.report.f120_gamma --gamma05-eval data/processed/runs/f54_full/evaluation`.

[Calibración SQN y cinco comandos para #54](reports/f54_calibration/README.md). Los YAML de cada variante se cargan directamente con `--reward-config`.

[Piloto de cinco recompensas SQN (#54)](reports/reward_study.md): resultados globales y por grupo, bootstrap, costos y huellas de checkpoints.

[Estabilidad, recompensa y ruido (#45)](reports/stability_summary.md): pérdidas, escala de Q y gradientes de SQN-B, nDCG por separado, piloto de #54 y placebo frente a semillas, sin entrenar (`python -m src.report.stability_summary`; requiere las corridas `SQN` y `SASRec` de `data/processed/runs/temporal/val`).
