# ADR-016 · Configuración SQN-Bias congelada para los controles

**Actualización del 28 de noviembre.** Las nuevas réplicas por semilla pasan a trabajo futuro. La evaluación final conserva el bootstrap pareado por usuario y el costo de las corridas. [Decisión de alcance](README.md#2026-11-28--una-semilla-en-la-entrega-final).

28 de noviembre de 2026 · Cierre de #64 (F11) sobre ADR-010, ADR-014 y ADR-015. Decisión de Carlos.

## Contexto

ADR-014 pide comparar dos candidatas de recompensa y elegir una para los controles. Ambas se entrenaron
desde cero en la misma versión (`6dbac8a`), con el presupuesto de SQN-B, y se evaluaron en los 115.779
usuarios de validation:

| Configuración | nDCG@10 | Mediana \|Δ_u\| | Diferencia con SQN-B (IC 95 %) | Mediana Δ con signo |
|---|---|---|---|---|
| SQN-B (control) | 0,2047 | 55,68 % | — | 15,4 % |
| Recortada 15 % | 0,2053 | 57,09 % | +1,41 [1,11, 1,71] | 20,6 % |
| Simétrica 15 % | 0,2045 | 58,75 % | +3,07 [2,78, 3,40] | 25,0 % |

Fuentes: [recortada](../../reports/f54_full/README.md) y [simétrica](../../reports/f64_full/README.md).
Las dos cumplen la tolerancia de calidad de ADR-010 frente a SASRec, globalmente y en los tres grupos.
Ninguna reduce el desajuste: las dos lo aumentan frente a SQN-B en los tres grupos, hacia canciones más
populares que el historial.

## Decisión

Los controles usan la **recortada al 15 %** (`relative_clipped`, α = 0,328683). Es, de las dos probadas, la
que menos aumentó el desajuste frente a SQN-B, y además tuvo el mayor nDCG. Aplica a SAC frente a SQN (#125),
γ = 0 frente a γ = 0,5 (#120) y la supervisión ponderada (#121). No se duplican los controles por fórmula.

Se usa una penalización y no B porque los controles ponen a prueba la hipótesis de que el problema es el
canal. En SQN la recomendación sale de la cabeza supervisada y la penalización llega al ranking solo a
través de Q y del encoder. En la supervisión ponderada pondera directamente la pérdida de la cabeza que
recomienda, y en SAC la pondera Q.

**Esto no es una mitigación lograda.** Elegir la recortada no significa que reduzca el desajuste: no lo
reduce. H1 tiene un resultado negativo con las dos candidatas, y así se informa.

## Configuración congelada

| Elemento | Valor |
|---|---|
| Recompensa | [`reports/f54_calibration/rewards/relative_clipped_15pct.yaml`](../../reports/f54_calibration/rewards/relative_clipped_15pct.yaml), SHA-256 `7b5a98c3…` |
| Fórmula | `r = B − α·min(\|P/m − 1\|, 1)` (ADR-015). B = 1, o 2 si la canción vuelve a escucharse en train |
| Escala | α = 0,328683. Atenuación media de B por transición del 15 %, calibrada en F9.2 sin mirar rankings. El costo conserva su escala original en [0, 1], sin otra normalización |
| SQN | γ = 0,5, Double Q `swap`, W = 50, d = 64, 2 capas, 2 cabezas, dropout 0,2 |
| Presupuesto | 10.000 usuarios de train, batch 512, lr 0,001, máximo 20 épocas, paciencia 6 |
| Selección del checkpoint | nDCG@10 en 5.000 usuarios de validation (md5 `1bb1f0f4…`); época 16 (contada desde 1) |
| Semilla y datos | Seed 42; huella del split `acc206cba619c281738a7c159dc7bb50`; `config/data.yaml` SHA-256 `099d826b…` |
| Código | Commit `6dbac8a` (rama `f8/sqn-reward-pilot`) |
| Checkpoint | SHA-256 `b9b15c7f…`, en la máquina de Elías (`data/processed/runs/f54_full/relative_clipped_15pct`). Manifiesto: [`reports/f54_full/manifest.json`](../../reports/f54_full/manifest.json) |

Cada equipo mide una época antes de las corridas completas de los controles. Las actualizaciones y el
criterio de selección deben ser los mismos que los de esta configuración.

## Test

Test ya se examinó en entregas anteriores para SASRec, SQN-B y los baselines
([sasrec_eval.md](../../reports/sasrec_eval.md), [sqn_eval.md](../../reports/sqn_eval.md),
[significance.md](../../reports/significance.md)), como declara ADR-010. Para las candidatas de recompensa no
se leyó test: la selección se hizo solo con validation.

## Límites

- **Una semilla:** la robustez entre entrenamientos queda para las réplicas (F15).
- **Orden no estable entre presupuestos:** en el piloto chico la simétrica fuerte era la de menor desajuste.
- **Margen estrecho:** la diferencia entre las dos candidatas es de 1,7 puntos. Se compararon contra el mismo control, pero no de forma pareada entre sí.
- **Checkpoint fuera del repo:** el checkpoint de la recortada solo existe en la máquina de Elías. Los controles se entrenan desde cero con esta recompensa y este presupuesto. Un control que necesite reusar el checkpoint debe obtenerlo de Elías o reentrenarlo con el comando del [protocolo](../../reports/f54_full/protocol.md).
