# ADR-008 — Objetivo TD de SQN: el Double Q del paper (dos redes alternadas)

- **Estado:** decidida
- **Fecha:** 2026-11-04
- **Decidió:** el equipo. Elias Ayaach (track A) la propuso con la evidencia de `reports/sqn_td_variants.md`.
- **Tareas:** F6.3 ([#42](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/42)). Corrige F6.2 y
  resuelve la discrepancia D9 de `planning/project_plan.yaml`.
- **Código:** `DoubleSQN` (`src/models/sqn/model.py`), `SwapStep` (`src/models/sqn/loss.py`),
  `SQNRecommender` y `sqn_train_config` (`src/models/sqn/recommender.py`)
- **Configuración:** `sequential.sqn.double_q: swap` y `sequential.sqn.train` en `config/data.yaml`

## Contexto

El plan pedía para F6.2 una "TD loss con red target/copia según Xin et al. (2020)". Lo que se implementó es
otra cosa:

- **Lo implementado:** una copia congelada de la red que se sincroniza cada `target_every` pasos, al estilo DQN.
  La red que aprende elige a\*, y la copia lo evalúa.
- **Lo que hace el paper:** el Algoritmo 1 de Xin et al. (2020) usa Double Q-learning como en van Hasselt
  (2010). Hay dos redes y ambas aprenden. En cada paso, una moneda decide cuál aprende y elige a\*; la otra lo
  evalúa. Nunca se copian.

La copia sincronizada fue una simplificación elegida a propósito (Carlos, F6.2): partir de una versión sencilla
para observar el comportamiento de SQN antes de implementar la del paper. Esta ADR registra lo que mostró esa
primera versión y por qué se pasa a la completa.

En F6.4 (`reports/sqn_stability.md`), Q(s,a) sube un escalón en cada sincronización y no converge con ninguna
recompensa ni con el placebo. Justo después de cada copia, la red que evalúa a\* es idéntica a la que lo eligió,
así que el sesgo del máximo entra completo al objetivo.

`reports/sqn_td_variants.md` comparó tres variantes con el mismo protocolo que F6.4: corte val, 1.000 usuarios,
recompensas B y C, una semilla. La lectura se fijó antes de entrenar.

| Variante | Q en la última época (B / C) | Q p99 / cota | nDCG@10 vs SASRec | Cumple las 3 condiciones |
|---|---|---|---|---|
| copia sincronizada (F6.2) | +17 % / +21 % | 1,43 / 2,15 | −0,9 % / +0,2 % | ninguna |
| paper, 5 épocas | +0,7 % / +2,1 % | 1,21 / 1,48 | −17,9 % / −11,3 % | ninguna (degrada) |
| paper, 10 épocas | −2,6 % / −1,5 % | 1,26 / 1,49 | −3,8 % / −2,7 % | B y C |
| max restringido al top-10 supervisado | +12 % / +15 % | 1,26 / 1,61 | −0,8 % / +1,1 % | ninguna |

## Decisión

1. **SQN usa el Double Q del Algoritmo 1 de Xin et al. (2020)** (`double_q: swap`).
   - Hay dos redes completas (`a` y `b`), que parten como copias idénticas.
   - En cada paso, una moneda con semilla fija elige cuál aprende. Esa red calcula L_s + L_Q y elige a\* entre
     lo no escuchado en s'. La otra evalúa Q(s', a\*) en modo eval y sin gradiente.
   - No hay sincronización, así que `target_every` no se usa.
2. **a\* se busca en todo el catálogo no escuchado**, como en el paper (`next_topk: null`). El max restringido
   al top-10 se probó y no se adopta: achica los escalones pero Q sigue creciendo, y agrega un hiperparámetro
   que el paper no tiene.
3. **Recomienda la red `a`.** El paper no dice con cuál recomienda, así que esta es una convención nuestra. Las
   dos redes se guardan en el checkpoint.
4. **SQN se entrena con el doble de épocas y de paciencia que SASRec** (`sequential.sqn.train`: 20 y 6). Cada
   red recibe la mitad de las actualizaciones; así recibe las mismas que SASRec. Con 5 épocas la variante perdía
   11–18 % de nDCG, y con 10 quedaba a 3–4 %. El early stopping en val sigue eligiendo la mejor época.
   `sqn_train_config(cfg)` lo aplica.

## Por qué

- Es la única variante que deja de crecer: Q se aplana cerca de E[r]/(1 − γ), el valor que predice el
  análisis de F6.4.
- Es fiel al paper que el proyecto replica, sin hiperparámetros nuevos.
- El costo está en épocas, no en calidad. A igual número de actualizaciones por red, la calidad queda cerca
  de SASRec.

## Consecuencias

- **Lo que cambia en la configuración.** El valor por defecto de `SQNRecommender` y de
  `python -m src.models.sqn.train` pasa a ser `swap`. Una corrida nueva lleva `double_q: swap` en su
  `config.json`, así que no reutiliza corridas de F6.2.
- **Lo que se conserva.**
  - `double_q: target` y `next_topk` siguen en el código, solo para reproducir F6.4 y
    `reports/sqn_td_variants.md`.
  - Esos estudios fijan F6.2 en su propio código (`sqn_stability.run_or_reuse`), así que sus reportes no cambian.
- **Lo que hay que reentrenar.** El SQN versionado con 10.000 usuarios (`runs/temporal/val/SQN/`) se entrenó con
  F6.2 y debe reentrenarse con este objetivo antes de F6.3 y F7. El costo es el doble de parámetros y el mismo
  cómputo por paso; con el doble de épocas, ~2× el tiempo de F6.2.
- **Lo que no resuelve.** Estabilizar Q no hace que la recompensa mueva el Top-K. En las tres variantes, el
  top-10 cambia frente al placebo menos que entre dos semillas de SASRec. El efecto sobre la popularidad
  (−4,6 / −2,9 pp) no se distingue del ruido de semilla (sd 4,1 pp). Cómo llega la señal de Q a la
  recomendación es la pregunta de ADR-004 (F7).
- **Lo que sigue abierto en F6.3.** La recompensa (B pasa el filtro de F6.4) y γ se deciden con este objetivo TD
  ya fijo.
