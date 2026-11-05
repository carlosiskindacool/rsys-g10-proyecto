# SQN final frente al baseline secuencial (F6.3)

_Generado por `src/report/sqn_eval.py` (k=10). Protocolo: [ADR-007](../docs/decisions/ADR-007-protocolo-evaluacion.md). Todas las cifras salen del código._

## Modelo

- **Objetivo:** L = L_s + L_Q, sin peso extra en L_Q. El TD usa el Double Q del Algoritmo 1 de Xin et al. (2020): dos redes que se alternan con una moneda y nunca se copian ([ADR-008](../docs/decisions/ADR-008-double-q-sqn.md)). Recomienda la cabeza supervisada de la red `a`.
- **Recompensa (ADR-002):** descubrir 1; descubrir y volver a escuchar en train 2. γ = 0.5, así que la cota de Q es 4. Es la candidata B de [`sqn_stability.md`](sqn_stability.md), pasa el filtro rehecho con este objetivo TD ([`sqn_stability_paper.md`](sqn_stability_paper.md)) y es la candidata conservadora de [`sqn_hparams.md`](sqn_hparams.md); se eligió en val.
- **Entrenamiento:** la arquitectura, el lr y el batch son los de SASRec (F5.3), con 10,000 usuarios. Se entrenó hasta 20 épocas con paciencia 6: el doble que SASRec, porque cada red recibe la mitad de las actualizaciones. Mejor época: 17 de 20 (ok), en 5.4 h.
- **Checkpoint:** `data/processed/runs/temporal/val/SQN/model.pt` (md5 `ae42eadc617a…`).

## Estabilidad (criterio de F6.3)

La lectura es la de F6.4 y `td_study`, fijada antes de entrenar. Se mide en la última época, con la instrumentación de `history.json -> monitor`.

| Medida | SQN | Criterio |
|---|---|---|
| Divergencia de la pérdida | no | no |
| Q p99 / cota | 1.26 | ≤ 1.5 |
| Q(s,a) medio en la última época | 3.21 | E[r]/(1−γ) ≈ 3.05 |
| Crecimiento de Q(s,a) medio en la última época | -0.2% | < 5% |
| Q(s,a) máximo en todo el entrenamiento | 7.47 | informativo |
| Brecha entre la red que elige a* y la que lo evalúa | 2.046 | informativo |
| ‖∇L_Q‖ / ‖∇L_s‖ en el codificador (mediana) | 0.61 | informativo |

Q(s,a) medio por época: 2.78 → 2.87 → 2.87 → 2.91 → 2.99 → 3.01 → 3.00 → 2.99 → 3.06 → 3.04 → 3.12 → 3.09 → 3.07 → 3.08 → 3.12 → 3.15 → 3.18 → 3.17 → 3.22 → 3.22.

**Veredicto: cumple** el criterio de estabilidad (sin divergencia, Q p99 ≤ 1.5 × cota y Q deja de crecer).

## Corte test (resultado oficial)

**115,779 usuarios**, los mismos que SASRec en F5.4. Se corre una sola vez, con la configuración ya cerrada en val; no se usó para elegir nada.

| Modelo | nDCG@10 | Recall@10 | Median %ΔMedian | ARP@10 |
|---|---|---|---|---|
| SASRec | 0.1946 | 0.09428 | +8.6% | 16,824 |
| SQN | 0.1961 | 0.09491 | +11.9% | 17,162 |

## Corte val

| Modelo | nDCG@10 | Recall@10 | Median %ΔMedian | ARP@10 |
|---|---|---|---|---|
| SASRec | 0.2030 | 0.09904 | +12.9% | 17,179 |
| SQN | 0.2047 | 0.09980 | +15.4% | 17,482 |

## Diferencia SQN − SASRec por usuario

Media de la diferencia por usuario, con IC 95 % por bootstrap (1000 remuestreos de usuarios). Es una lectura preliminar: el test pareado del proyecto es F4.4.

| Corte | Métrica | SQN − SASRec | relativo | IC 95 % | excluye 0 |
|---|---|---|---|---|---|
| val | nDCG@10 | +0.0017 | +0.8% | [+0.0012, +0.0022] | sí |
| val | Recall@10 | +0.0008 | +0.8% | [+0.0003, +0.0012] | sí |
| val | ARP@10 | +303 | +1.8% | [+266, +339] | sí |
| test | nDCG@10 | +0.0015 | +0.8% | [+0.0010, +0.0020] | sí |
| test | Recall@10 | +0.0006 | +0.7% | [+0.0001, +0.0011] | sí |
| test | ARP@10 | +338 | +2.0% | [+302, +372] | sí |

Median %ΔMedian es una mediana entre usuarios, sin diferencia pareada. En test cambia +3.3 pp. Como referencia de ruido, en F6.4 cinco semillas de SASRec (1.000 usuarios) variaron esta métrica con desviación estándar 4,1 pp ([`sqn_td_variants.md`](sqn_td_variants.md)).

## Por tercil de mainstreaminess (corte test)

**Median %ΔMedian**

| Modelo | niche | middle | mainstream |
|---|---|---|---|
| SASRec | +13.7% | +6.1% | +6.1% |
| SQN | +18.8% | +8.9% | +8.6% |

**nDCG@10**

| Modelo | niche | middle | mainstream |
|---|---|---|---|
| SASRec | 0.1930 | 0.2039 | 0.1870 |
| SQN | 0.1951 | 0.2055 | 0.1878 |

Los terciles están confundidos con el largo del historial (ver [`stratified.md`](stratified.md)).

## Entrenamiento

![fig18_sqn_final](figures/fig18_sqn_final.png)

## Límites

- Es una semilla. Las diferencias de nDCG@10 de pocos puntos porcentuales pueden ser ruido de entrenamiento: con 1.000 usuarios, dos semillas de SASRec comparten solo ~41 % del top-10. El bootstrap mide la variación entre usuarios, no entre entrenamientos.
- La cabeza Q no recomienda: solo actúa a través del codificador compartido. Si el SQN cambia o no el Top-K por la recompensa lo estudia F7 (ADR-004).
- Evaluación en `mps`; 35 s (test) y 34 s (val), cuando se calculó.
