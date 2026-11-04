# Búsqueda de recompensa, γ y target_every de SQN (F6.3)

_Generado por `src/report/sqn_hparams.py`. Todas las cifras salen del código y se miden en el corte `val` ([ADR-007](../docs/decisions/ADR-007-protocolo-evaluacion.md)); el corte `test` no se consulta._

## Protocolo

- **Pérdida:** L = L_s + L_Q (ADR-001, ADR-002); Double Q-learning con máximo solo sobre ítems no escuchados.
- **Fijo (F5.3):** W 50, d 64, 2 capas, 2 cabezas, dropout 0.2, lr 0.001, batch 512. Recompensa de descubrir = 1.
- **Búsqueda:** 1,000 usuarios de entrenamiento, hasta 5 épocas (patience 2), una semilla, un valor a la vez respecto de los de partida (re-escucha 5, γ 0.5, target_every 1000). Validación sobre 5,000 usuarios fijos, la misma muestra de SASRec.
- **Dispositivo:** `mps`.

## Cómo se elige (y por qué no por nDCG)

Con 1.000 usuarios, una semilla y pocas épocas las diferencias de nDCG@10 son pequeñas: en F5.3 las 11 configuraciones quedaron dentro de ~2 % de ruido. Elegir por la décima del nDCG sería elegir ruido, así que:

1. **Estabilidad primero.** Una configuración es inestable si diverge, si algo no es finito o si la escala de Q (acción tomada y máximo del siguiente estado, que es lo que bootstrapea el objetivo) supera 1.5 × recompensa_max / (1 − γ), la cota teórica de Q. La escala es el **percentil 99** de |Q|; la otra estadística se muestra igual.
2. **Diferencias claras.** Entre las estables, un valor distinto del de partida solo se adopta si mejora el nDCG@10 de val en más de 5%. Si no, se conserva el de partida.

> **Ronda 2.** La ronda 1 ([sqn_hparams_ronda1.md](sqn_hparams_ronda1.md), conservada) midió la escala de Q con el máximo y marcó inestables las 5 configuraciones con γ = 0,5; además su mejor recompensa (2) quedó en el borde de la grilla. Esta ronda agrega recompensa 1 y mide la escala con el percentil 99 (el máximo sobre 56.512 acciones sobreestima por construcción). Es un ajuste posterior a ver la ronda 1, con los mismos umbrales; el máximo sigue en la tabla.

## Resultados (val)

| Factor | Valor | re-escucha | γ | every | nDCG@10 | Recall@10 | Δ vs base | Épocas | Min | Estado | Q p99 | Q máx | Cota | p99/cota | máx/cota | L_s | L_Q | Estable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | — | 5 | 0.5 | 1000 | 0.1236 | 0.0593 | +0.0% | 5 | 7.8 | ok | 17.77 | 19.82 | 10.0 | 1.78 | 1.98 | 5.89 | 3.555 | **NO** |
| relisten | 1 | 1 | 0.5 | 1000 | 0.1557 | 0.0777 | +26.0% | 5 | 8.3 | ok | 5.74 | 6.59 | 2.0 | 2.87 | 3.29 | 4.49 | 1.010 | **NO** |
| relisten | 2 | 2 | 0.5 | 1000 | 0.1536 | 0.0758 | +24.3% | 5 | 9.0 | ok | 7.44 | 8.48 | 4.0 | 1.86 | 2.12 | 4.58 | 1.235 | **NO** |
| relisten | 10 | 10 | 0.5 | 1000 | 0.0402 | 0.0179 | -67.5% | 5 | 9.7 | ok | 32.08 | 32.86 | 20.0 | 1.60 | 1.64 | 8.85 | 13.239 | **NO** |
| gamma | 0.9 | 5 | 0.9 | 1000 | 0.1016 | 0.0486 | -17.8% | 5 | 9.0 | ok | 31.93 | 32.58 | 50.0 | 0.64 | 0.65 | 6.91 | 77.195 | sí |
| target_every | 200 | 5 | 0.5 | 200 | 0.1085 | 0.0518 | -12.3% | 5 | 9.1 | ok | 21.50 | 22.39 | 10.0 | 2.15 | 2.24 | 6.64 | 2.215 | **NO** |
| target_every | 3000 | 5 | 0.5 | 3000 | 0.1302 | 0.0634 | +5.3% | 5 | 8.5 | ok | 14.38 | 16.00 | 10.0 | 1.44 | 1.60 | 5.67 | 7.225 | sí |

Referencia: SASRec con este mismo protocolo (muestra de 1,000 usuarios): nDCG@10 0.1550.

`Q p99` y `Q máx` son el percentil 99 y el máximo de |Q| (el mayor entre Q(s,a) y el máximo de Q(s') sobre ítems no escuchados) sobre 20 batches de transiciones de train con el modelo final; `p99/cota` y `máx/cota` los comparan con la cota teórica; `L_s` y `L_Q` son las pérdidas en esa muestra (en `eval`, la red como su propio target).

## Decisión

| Parámetro | Valor elegido | Motivo |
|---|---|---|
| recompensa re-escucha | **5** | REQUIERE DECISIÓN: ninguna configuración estable |
| γ | **0.5** | REQUIERE DECISIÓN: el valor de partida es inestable y la única alternativa estable empeora el nDCG@10 (-17.8%); no se adopta automáticamente |
| target_every | **3000** | el valor de partida es inestable; mejor configuración estable |

> ⚠ Configuraciones inestables: SQN_r5_g0.5_e1000_u1000, SQN_r1_g0.5_e1000_u1000, SQN_r2_g0.5_e1000_u1000, SQN_r10_g0.5_e1000_u1000, SQN_r5_g0.5_e200_u1000.

## Limitaciones

- Un factor a la vez: **la combinación elegida no fue probada**. Antes de usarla, correr `python -m src.models.sqn.train` con los valores nuevos y revisar que siga estable.
- Muestra pequeña, pocas épocas y una semilla: no distingue diferencias de unos pocos puntos de nDCG. `target_every` alto (3000) en 5 épocas de ~670 pasos implica una sola sincronización de la red target.
- La estabilidad se mide con Q al final de la corrida. Las curvas por paso de Q, TD error y gradientes llegan con F6.4 y deberían revisarse antes de dar F6.3 por cerrada.
- Se elige solo con val y sin mirar sesgo ni test (ADR-007); el efecto de la recompensa sobre el sesgo se estudia en fases posteriores.

## Para aplicar

Editar `config/data.yaml -> sequential.sqn` con los valores elegidos (quitar «provisorio»), entrenar con `python -m src.models.sqn.train`, actualizar la bitácora y abrir el PR.
