# Póster (D-H4, #74) — estructura propuesta

Formato: A0 vertical, 3 columnas. Plantillas del curso:
[`posters/plantillas y ejemplos`](https://github.com/PUC-RecSys-Class/RecSysPUC-2026-2/tree/master/posters/plantillas%20y%20ejemplos).
Sesión: jueves 3 de diciembre, póster impreso.

Boceto visual sobre `poster_template.pptx`: [`poster/boceto_poster.pptx`](../poster/boceto_poster.pptx) (vista previa: [`poster/boceto_poster.png`](../poster/boceto_poster.png)). Se regenera con `python poster/build_boceto.py`; las cifras se leen de los reportes.

## Encabezado

- Título
- Autores (grupo 10), IIC3633, logo UC

## Columna 1 — Problema

1. Motivación
2. Pregunta de investigación ([hilo lógico §1](../docs/hilo_logico_investigacion.md))
3. Datos: Music4All-Onion, split temporal — figura `reports/figures/fig2_long_tail.png`
4. Métrica de desajuste Δ_u y criterio de calidad ([evaluación final](../docs/evaluacion_final.md), [ADR-010](../docs/decisions/ADR-010-reenfoque-cierre.md))

## Columna 2 — Método

1. SQN sobre SASRec — diagrama (`docs/sqn_arquitectura.html`)
2. SQN-Bias: recompensa recortada ([ADR-015](../docs/decisions/ADR-015-recompensa-por-cancion.md), [ADR-016](../docs/decisions/ADR-016-configuracion-sqn-bias-controles.md))
3. Re-ranking por mediana ([reranking.md](../reports/reranking.md))
4. Controles: γ = 0 vs 0,5 (#120), supervisión ponderada (#121), SAC vs SQN (#125)

## Columna 3 — Resultados

1. Tabla: calidad y desajuste por modelo en validation
   ([suite final](../reports/final_metrics_val.md), [recortada](../reports/f54_full/README.md),
   [simétrica](../reports/f64_full/README.md), [re-ranking](../reports/reranking.md),
   [SAC-B](../reports/sac_b_full_comparison.md))
2. Figura: frontera calidad–desajuste — `reports/figures/reranking_frontier.png`
3. Figura: Δ por grupo de usuario — `reports/figures/fig4_delta_por_grupo.png`
4. Controles (#120, #121, #125) — pendiente
5. Conclusiones
6. Límites
7. Referencias
