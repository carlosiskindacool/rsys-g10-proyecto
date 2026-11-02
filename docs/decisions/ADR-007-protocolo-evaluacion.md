# ADR-007 — Protocolo de evaluación sobre el split temporal

- **Estado:** decidida
- **Fecha:** 2026-11-01
- **Decidió:** Elias Ayaach (track A), al implementar F3.1–F3.3; parte de la propuesta de `docs/data_layer.md`
- **Tareas:** F3.1 ([#26](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/26)), F3.3
  ([#28](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/28)); obligatorio también para F5.4 y F6.3
- **Código:** `load_temporal_dataset(cut)` en `src/data/loader.py`, `Recommender.set_history`,
  `src/eval/persist.py`

## Contexto

Con el split temporal (ADR-006) hay que fijar cómo se evalúa, para que baselines clásicos, SASRec y SQN se
comparen bajo exactamente el mismo protocolo. La guía de datos dejó abierta una pregunta: si los baselines usan
también val como historial al evaluar en test.

## Decisión

Una evaluación ocurre en un **corte**: `val` (para elegir hiperparámetros) o `test` (solo para el resultado
final).

| Pieza | Regla |
|---|---|
| Parámetros del modelo | Se ajustan **solo con train**, en los dos cortes (similitudes de ItemKNN, ranking de MostPopular, pesos de SASRec/SQN). |
| Entrada del usuario | Todo lo que escuchó **antes del corte**: train en el corte `val`; train + val en el corte `test`. Un modelo secuencial lo lee como su estado; un baseline, como su vector de historial (`set_history`). |
| Lista | Top-10 por usuario sobre el catálogo completo, excluyendo todo lo escuchado antes del corte. |
| Relevantes | Los descubrimientos del tramo: los de val en el corte `val`, los de test en el corte `test`. |
| Usuarios | Los 115.779 elegibles del split. Si un modelo se evalúa sobre una muestra, la comparación se hace sobre la misma muestra (las métricas por usuario quedan guardadas para eso). |
| Métricas de sesgo | `P(i)` y el historial de %ΔMedian salen **solo de train** (F1.6), en los dos cortes. |
| Lo que se guarda | Las listas Top-K, las métricas por usuario y la configuración exacta (F3.1), en `data/processed/runs/temporal/<corte>/<modelo>/`. |

## Por qué

- **Simetría:** todos los modelos ven la misma información en el mismo momento. Un modelo secuencial usa
  naturalmente los eventos de val como contexto al predecir test; con `set_history`, los baselines también, sin
  re-entrenar.
- **Sin fuga:** nada que se ajusta (parámetros, popularidad, perfiles) mira val ni test.
- **Excluir lo escuchado antes del corte** es la regla de descubrimiento de ADR-002 y la misma de H1.

## Consecuencias

- Las cifras del corte `test` no son comparables una a una con H1: cambian el split (temporal) y los
  relevantes (descubrimientos futuros).
- **Elegir cualquier cosa** (ventana de SASRec, γ, α, β, recompensas) **se hace con el corte `val`.** El corte
  `test` se corre al final.
