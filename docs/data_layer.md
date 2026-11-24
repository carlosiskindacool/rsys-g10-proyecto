# Capa de datos para los modelos

Guía para quien implemente SASRec, SQN o cualquier modelo nuevo (tracks B y C). Explica qué datos existen,
cómo se leen y cómo se arman los ejemplos de entrenamiento sin romper las decisiones del proyecto. La capa de
datos es del track A: si necesitas algo que no está aquí, pídelo en lugar de recalcularlo por tu cuenta.

## 1. De dónde viene cada cosa

```
Zenodo (md5)
  └─ archivo de eventos: 253M escuchas (usuario, canción, timestamp)
       └─ F1.1  secuencias temporales      data/processed/sequences/        make sequences
            └─ F1.5  split temporal         data/processed/splits/temporal/  make temporal-split
                 └─ F1.6  popularidad y perfiles con train temporal          (mismo comando)
                      └─ modelos: SASRec (F5), SQN (F6), baselines temporales (F3)
```

Hay además una capa de H1 (`interactions.parquet`, `splits/seed_42/`) con un split **aleatorio**. Sirve
solo para reproducir H1: **no la uses para modelos secuenciales**, porque no tiene tiempo y sus `play_count`
suman escuchas de todo el período, incluido lo que en el split temporal es test.

## 2. Setup

```bash
make sequences        # descarga si falta + tablas globales + secuencias (~6 min)
make temporal-split   # split temporal (~20 s)
```

Comprueba que `content_md5` en `data/processed/sequences/info.json` sea `ed1710192c25665e201b66fea306a614`.

## 3. Identificadores

- `user_idx`: 0..119.139; `item_idx`: 0..56.511. Son estables: no cambian entre corridas ni entre máquinas.
- `data/processed/items.parquet` y `users.parquet` traducen a los ids originales (`track_id`, `user_id`).
- El catálogo **nunca se filtra**: los modelos rankean las 56.512 canciones.

## 4. Secuencias (F1.1)

Una fila por escucha: `user_idx, item_idx, ts` (segundos desde 1970) `, is_first_listen`. Ordenadas por
usuario y cronológicamente.

```python
from src.data.temporal import load_sequences
ev = load_sequences(users=[0, 1, 2])
```

- **No cargues las 253M filas.** Pasa `users=...` con una muestra, o recorre las partes de
  `data/processed/sequences/` (`info.json` → `parts`). 2.000 usuarios son ~4,4M eventos y cargan en ~2 s.
- `is_first_listen` marca la primera vez que el usuario escucha esa canción: un **descubrimiento**. El ~80%
  de las escuchas son re-escuchas.
- Reglas ya aplicadas: se excluye un usuario con timestamps de 1970, y los empates en el mismo segundo siguen
  el orden del archivo ([ADR-005](decisions/ADR-005-timestamps.md)).

## 5. Split temporal (F1.5)

```python
from src.data.temporal_split import load_temporal_split
train, val, test, bnd = load_temporal_split()
```

| Tabla | Contenido |
|---|---|
| `train` | Pares `(user_idx, item_idx, play_count)` contando **solo** escuchas de la ventana de train. Mismo esquema que H1: lo usan los baselines clásicos y la popularidad. |
| `val`, `test` | Descubrimientos de cada tramo: `(user_idx, item_idx, ts)`. Son los objetivos a evaluar. |
| `bnd` | Por usuario: `n_train/n_val/n_test` y `train_end`, `val_end` (posición del primer evento de val y de test). |

Regla ([ADR-006](decisions/ADR-006-split-temporal.md)): los descubrimientos de cada usuario se reparten
80/10/10 en orden cronológico, y cada escucha queda en el tramo donde ocurre. 115.779 usuarios; train
40,0M pares, val y test 5,0M descubrimientos cada uno.

Para cortar las secuencias de una muestra de usuarios en los tres tramos:

```python
import numpy as np
users = bnd.user_idx.sample(2000, random_state=0)
ev = load_sequences(users=users)
ev["pos"] = ev.groupby("user_idx").cumcount()
ev = ev.merge(bnd[["user_idx", "train_end", "val_end"]], on="user_idx")
ev["seg"] = np.select([ev.pos < ev.train_end, ev.pos < ev.val_end], ["train", "val"], "test")
```

## 6. Cómo armar los ejemplos de entrenamiento

Estas reglas salen de las decisiones ya tomadas; están resumidas aquí para no tener que leer los ADR.

**Qué es una trayectoria.** Cada usuario es una sola trayectoria continua, sin cortes por sesión
([ADR-003](decisions/ADR-003-sesiones.md)).

**Qué se predice** ([ADR-002](decisions/ADR-002-re-escuchas.md)):

| Pieza | Regla |
|---|---|
| Punto de decisión | Cada descubrimiento (`is_first_listen`) con al menos un evento previo |
| Estado `s_t` | Los últimos W **eventos** antes del punto de decisión, re-escuchas incluidas (W se fija en F5.2) |
| Objetivo / acción `a_t` | La canción descubierta |
| Ítems ocultos en el softmax | Todo lo que el usuario ya escuchó antes de `t`: nunca puede ser el objetivo |

Una ventana de 50 eventos abarca ~110 días y ~15 ítems nuevos; una de 200, ~289 días y ~47 ítems nuevos
(`reports/sessions.md`).

**Qué tramo usa cada cosa:**

- **Entrenar:** puntos de decisión con `seg == "train"`. En la muestra de 2.000 usuarios son ~705.000
  (mediana de ~150 por usuario).
- **Validar** (elegir hiperparámetros, ventana, recompensas): puntos de decisión de `val`. El estado puede
  usar todo el pasado, incluido train.
- **Test:** solo para el resultado final. Nunca para elegir nada.

**Transiciones de SQN (F6.1)** — una por descubrimiento:

- `s_{t+1}` es el estado justo antes del siguiente descubrimiento, e incluye las re-escuchas de entremedio.
- El último descubrimiento de train de cada usuario es terminal.
- El máximo del objetivo TD se toma solo sobre canciones que el usuario no ha escuchado en `s_{t+1}`.
- La recompensa de relevancia del SQN base distingue "descubrió" de "descubrió y volvió a escuchar". Esas
  re-escuchas se cuentan **solo dentro de la ventana de train**, nunca desde el archivo de counts ni desde
  `interactions.parquet`, que incluyen test.

## 7. Evaluación

- Se rankea el catálogo completo menos lo que el usuario ya escuchó (`exclude_seen`, como en H1).
- Suite final (ADR-010): nDCG/Recall@10, magnitud y signo del desajuste de mediana y calidad regional,
  con grupos/quintiles fijados desde train. [API y reproducción](evaluacion_final.md). Las métricas de
  exposición quedan únicamente en compatibilidad histórica; no forman parte de las salidas finales.
- **Popularidad y perfiles (F1.6):** calculados solo con el train temporal, con las mismas definiciones que H1.

  ```python
  from src.data.temporal_split import load_temporal_popularity
  pop, prof = load_temporal_popularity()
  # pop:  item_idx, play_count, unique_user_count, popularity (= P(i)), log_popularity, pop_rank,
  #       pop_percentile, item_group (head / middle / tail / unseen)
  # prof: user_idx, n_items, mean_pop, median_pop, mainstreaminess, user_group (niche / middle / mainstream)
  ```

  Gini de la popularidad 0,684 y el 10% más popular concentra el 52,1% de las escuchas de train (en H1: 0,653
  y 50,1%). 98 canciones no tienen escuchas en train (`item_group == "unseen"`).

  ```python
  from src.data.temporal_split import load_temporal_popularity
  pop, prof = load_temporal_popularity()
  # pop:  item_idx, play_count, unique_user_count, popularity (= P(i)), log_popularity, pop_rank,
  #       pop_percentile, item_group (head / middle / tail / unseen)
  # prof: user_idx, n_items, mean_pop, median_pop, mainstreaminess, user_group (niche / middle / mainstream)
  ```

  Gini de la popularidad 0,684 y el 10% más popular concentra el 52,1% de las escuchas de train (en H1: 0,653
  y 50,1%). 98 canciones no tienen escuchas en train (`item_group == "unseen"`).

**Protocolo de evaluación ([ADR-007](decisions/ADR-007-protocolo-evaluacion.md), obligatorio para F5.4 y
F6.3).** Una evaluación ocurre en un corte: `val` para elegir, `test` solo para el resultado final.

| Pieza | Regla |
|---|---|
| Parámetros | Solo con train, en los dos cortes |
| Entrada del usuario | Todo lo escuchado antes del corte: train en `val`; train + val en `test` |
| Lista | Top-10 sobre el catálogo completo, sin nada escuchado antes del corte |
| Relevantes | Descubrimientos del tramo |
| Sesgo | `P(i)` e historial de %ΔMedian solo de train |

```python
from src.data.loader import load_temporal_dataset
from src.eval.runner import evaluate
from src.eval.persist import save_run

d = load_temporal_dataset("val")       # o "test" al final
m.fit(d)                               # baselines; tu modelo se entrena con train
m.set_history(d.history_csr)           # lo escuchado antes del corte
per_user, recs = evaluate(m, d, k=10)  # suite final temporal (ADR-010)
save_run(run_dir, d.eval_user_idx, recs, per_user, config)   # F3.1: guarda listas y configuración
```

Un modelo secuencial que no herede de `Recommender` puede generar sus listas por su cuenta y puntuarlas con
`src.eval.persist.score_lists(recs, users, d)`: el resultado es idéntico a `evaluate`. Los baselines ya
evaluados están en `reports/baselines_temporal.md` y sus listas en `data/processed/runs/temporal/`.

## 8. Lo que no se hace

- Recalcular popularidad, perfiles o grupos por tu cuenta: vienen de F1.6.
- Usar `interactions.parquet` o el archivo de counts para modelos temporales.
- Elegir cualquier cosa mirando test.
- Filtrar el catálogo por popularidad.
- Modificar `src/data/` o `config/data.yaml` sin pasar por el track A.

## 9. Estado de la capa de datos

Nada pendiente para el Midterm: F1.1–F1.6, F3.1–F3.3 y el protocolo (ADR-007) están listos. Si te falta
algo, pídelo al track A.
| Tarea | Qué agrega |
|---|---|
| F3.1 | Persistir las listas Top-K y la configuración exacta de evaluación |
| F3.2 | Un loader del split temporal con la misma API que `load_dataset` de H1 |
