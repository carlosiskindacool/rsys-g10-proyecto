# Re-ranking por mediana (F12.1 / #122)

El objetivo de [ADR-010](decisions/ADR-010-reenfoque-cierre.md) se implementa en `src/rerank/`.
Selecciona K ítems desde candidatos elegibles para maximizar

```text
suma_i q_u(i) - lambda * abs(mediana(P(lista)) - m_u) / m_u
```

P(i) y m_u vienen de train. K=10; q es softmax de los logits supervisados **dentro del
pool Top-N**. Es una señal de relevancia estimada, no una probabilidad calibrada de interés.
La inferencia de SQN usa su cabeza supervisada, no Q. SAC/control ponderado/GRU-CE futuros
se pueden incorporar mediante la interfaz de puntuación descrita abajo.

## Contrato de candidatos, orden y optimalidad

- Puntuar el catálogo elegible completo con los pesos entrenados; excluir todo lo escuchado
  antes del corte (train en val, train+val en test).
- Tomar Top-N por logit descendente y, en empate exacto, item_idx ascendente. Este desempate
  puede diferir del `torch.topk` histórico. La comparación utiliza una base nueva guardada
  con **el mismo pool y desempate** que el re-ranking; lambda=0 la reproduce exactamente, incluso con underflow del softmax.
- Ordenar candidatos por popularidad ascendente/item_idx ascendente. Para K par, cada conjunto
  factible tiene una pareja central. Con ella fija, la penalización queda fija y basta elegir
  los mejores K/2-1 scores anteriores y posteriores. Enumerar todas las parejas factibles
  cubre el óptimo del objetivo aditivo en este pool, salvo precisión ordinaria float64.
- Se precomputan completaciones y se evalúa una matriz N×N. Memoria/parejas cuadráticas;
  completar tiene costo pequeño al mantener solo K/2-1 ítems por lado.
- La salida y la base se ordenan por q descendente, logit raw descendente cuando q empata
  (incluido underflow/precisión numérica), y finalmente item_idx ascendente. Las completaciones
  usan el mismo desempate; el logit secundario no altera el objetivo principal. En igualdad de objetivo se
  prefiere la base; entre parejas centrales se usa su orden determinista por popularidad/id.
- La exactitud cubre el objetivo y pool declarados. No es optimalidad de nDCG ni del catálogo
  completo. No permite introducir ítems fuera del Top-N. Los pools de modelos distintos
  pueden ser distintos; su protocolo es común, su contenido se registra por separado.

N=100 está predeclarado para el piloto. q cambia si N cambia: una misma lambda no es
automáticamente comparable entre N/modelos. `benchmark_sizes` mide costo a diferentes N,
sin seleccionar N por resultados de calidad. La selección de lambda corresponde a F12.2,
solo con validation y la restricción de calidad acordada.

Casos límite: m_u no finita o <=0 conserva la base y registra `invalid_history_median`;
el desajuste permanece indefinido. Pools con menos de K devuelven estado explícito en la
función pura; los adaptadores de evaluación fija los rechazan sin rellenar ni duplicar.
K impar y entradas no finitas/duplicadas generan error explícito.

## Comandos probados y entrega a Carlos

```bash
.venv/bin/python -m pytest -q tests/test_median_rerank.py
.venv/bin/python -m src.rerank.run --model SASRec
.venv/bin/python -m src.rerank.run --model SQN
```

Lee `config/rerank.yaml`: CPU, 64 usuarios deterministas de validation, N=100 y lambda
de smoke 0/0.1. Usa checkpoints existentes de `data/processed/runs/temporal/val/` sin entrenar.
Se guardan base, lambda=0 y lambda=0.1 y se puntúan con la suite final. Esto verifica el
componente y su costo, no constituye la frontera F12.2 ni una conclusión de mitigación.

Reportes generados por código:

- [SASRec](../reports/rerank_optimizer_smoke_sasrec.md).
- [SQN](../reports/rerank_optimizer_smoke_sqn.md).

Para reutilizar exactamente los scores y candidatos sin volver a inferir:

```bash
.venv/bin/python -m src.rerank.run \
  --candidates data/processed/runs/rerank_smoke/val/SASRec
```

Cambios de pesos se declaran en una copia de `config/rerank.yaml` pasada con `--config`.
K/N/normalización se mantienen al reutilizar un snapshot. Los directorios por lambda
persisten listas, configuración y resultados por usuario. Para F12.2 Carlos debe fijar
su pequeño rango de lambda, cohorte/budget y outputs antes de evaluar la frontera.
`--limit 0` solicita explícitamente la cohorte completa; no es el valor por defecto.
El benchmark de tamaños se limita al subconjunto configurado aunque la cohorte sea mayor.
Un corte `test` está disponible para evaluación final con decisiones ya fijadas; este
piloto usa únicamente `val` y no selecciona hiperparámetros con test.

## Frontera F12.2 (#123)

`config/rerank_frontier.yaml` declara `lambdas` y activa el modo frontera de `src.rerank.run`:
cohorte completa por defecto (`users: 0`), salidas en `data/processed/runs/rerank_frontier/<corte>/<modelo>/`
y nota técnica por modelo en `run_report.md` de ese directorio. Sin `lambdas` se conserva el smoke
anterior, con sus mismas rutas y reportes. La grilla incluye 0 (verificación de la base) y llega a la
saturación del optimizador; se fijó antes de examinar resultados, con cantidades del pool que no usan
relevantes de validation.

```bash
.venv/bin/python -m src.rerank.run --model SASRec --config config/rerank_frontier.yaml
.venv/bin/python -m src.rerank.run --model SQN --config config/rerank_frontier.yaml
.venv/bin/python -m src.report.reranking_frontier          # --n-boot 20 solo para una prueba rápida
```

`src.report.reranking_frontier` no infiere ni entrena: verifica que todas las corridas usen los mismos
parámetros de re-ranking (grilla, N, normalización y desempates), la cohorte completa y el snapshot de candidatos; vuelve a puntuar cada lista con la
suite final y aplica `quality_gate` contra `SASRec_eval` (las listas originales de SASRec), global y en
cada grupo. Elige λ por modelo con la regla de ADR-010 y declara si ningún punto cumple o si el elegido
queda en el borde de la grilla. Genera `reports/reranking.md`, la figura `reports/figures/reranking_frontier.png`,
los CSV `reports/reranking_frontier_*.csv` y el manifiesto `reports/reranking_frontier.json`.
Los modelos futuros (SQN-Bias, SAC, control ponderado) reutilizan el mismo comando con `--model-class`
y se agregan en `frontier.models`.

## Artefactos

En `data/processed/runs/rerank_smoke/<corte>/<modelo>/`:

- `candidates.parquet`: user_idx, candidate_rank, item_idx, raw_score, q, popularity.
- `candidate_config.json`: huella de split, corte/K/N, normalización, reglas de desempate,
  hashes SHA-256 de checkpoint/configuración/candidatos y tiempos de generación.
- `rerank_settings.json`: parámetros de la ejecución y hash del archivo de configuración.
- `base/` y `lambda_<valor>/`: topk.parquet, per_user.parquet y config.json, compatibles
  con la suite final. Comparar siempre cada modelo con su propia base de este pool.
- `lambda_<valor>/optimizer_details.parquet`: estado, objetivo optimizado/base, parejas
  y desajuste individual. El objetivo no empeora frente a base salvo redondeo float64.
- `benchmark.csv`, `summary.csv`: costo medido y medidas del piloto, producidos por código.

La recarga valida hash, corte/huella de train, q/normalización, popularidad y exclusiones.
No modifica checkpoints ni listas originales de las entregas anteriores.

## API de integración

```python
from src.rerank import MedianReranker, candidate_pools, rerank_pools

base = ...  # recomendador ya ajustado/cargado; set_history(data.history_csr)
wrapped = MedianReranker(base, data, n_candidates=100, penalty=0.1)
recs = wrapped.recommend_batch(users, k=10)
```

Los wrappers SASRec compatibles proporcionan `model(seq,exclude)`, `store`, `window`,
`cut`, `device` y el CSR del historial. DoubleSQN delega forward a la supervisada de a.
Otros proveedores pueden implementar `score_catalog_batch(users)` devolviendo una matriz
de logits sobre el catálogo completo con vistos en -inf. `--model-class modulo:Clase`
permite cargar otro wrapper que implemente `from_run(...).fit(data).set_history(...)`.

Pruebas cubren búsqueda exhaustiva con K=2/4/6/10, empates de popularidad/scores, lambda0,
inputs preservados, referencias inválidas, pools cortos, exclusión de vistos y cambio
arbitrario de Q sin alterar los candidatos supervisados de DoubleSQN.
