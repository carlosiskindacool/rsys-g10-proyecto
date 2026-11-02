# Baselines bajo el split temporal (F3.3)

_Generado por `src/report/baselines_temporal.py` (k=10, seed=42). Protocolo: [ADR-007](../docs/decisions/ADR-007-protocolo-evaluacion.md). Split: [ADR-006](../docs/decisions/ADR-006-split-temporal.md). Todas las cifras salen del código._

## Protocolo en una línea

Parámetros, popularidad y perfiles solo con train; la entrada de cada usuario es todo lo que escuchó antes del corte (train en `val`, train + val en `test`); se rankea el catálogo completo menos lo ya escuchado; relevantes = descubrimientos del tramo. 115,779 usuarios.

## Corte test (resultado)

| Modelo | nDCG@10 | Recall@10 | Median %ΔMedian | ARP@10 |
|---|---|---|---|---|
| Random | 0.0009 | 0.00019 | -84.6% | 3,171 |
| MostPopular | 0.0206 | 0.00707 | +1,322.4% | 123,887 |
| ItemKNN | 0.0795 | 0.05055 | +46.5% | 19,401 |
| ItemKNN(k=50) | 0.0775 | 0.05057 | +32.4% | 17,219 |

![Calidad frente a sesgo, split temporal](figures/fig8_accuracy_vs_bias_temporal.png)

## Corte val (el que se usa para elegir hiperparámetros)

| Modelo | nDCG@10 | Recall@10 | Median %ΔMedian | ARP@10 |
|---|---|---|---|---|
| Random | 0.0008 | 0.00016 | -84.6% | 3,177 |
| MostPopular | 0.0207 | 0.00673 | +1,328.3% | 124,387 |
| ItemKNN | 0.0881 | 0.05657 | +44.8% | 19,179 |
| ItemKNN(k=50) | 0.0854 | 0.05621 | +31.2% | 17,075 |

## Comparación con H1

H1 usaba un split aleatorio 80/20 por usuario: test eran ítems del propio período del usuario, no descubrimientos futuros. Las cifras no son comparables una a una; lo que se compara es el orden y la forma del compromiso calidad-sesgo.

| Modelo | nDCG@10 H1 | nDCG@10 temporal | %ΔMedian H1 | %ΔMedian temporal |
|---|---|---|---|---|
| Random | 0.0016 | 0.0009 | -81.4% | -84.6% |
| MostPopular | 0.0481 | 0.0206 | +1,476.0% | +1,322.4% |
| ItemKNN | 0.4723 | 0.0795 | +63.8% | +46.5% |
| ItemKNN(k=50) | 0.4826 | 0.0775 | +48.2% | +32.4% |

## Por tercil de mainstreaminess (corte test)

**Median %ΔMedian**

| Modelo | niche | middle | mainstream |
|---|---|---|---|
| Random | -72.5% | -84.7% | -90.8% |
| MostPopular | +2,318.5% | +1,324.6% | +793.9% |
| ItemKNN | +38.0% | +51.2% | +50.5% |
| ItemKNN(k=50) | +33.2% | +34.9% | +29.3% |

**nDCG@10**

| Modelo | niche | middle | mainstream |
|---|---|---|---|
| Random | 0.0011 | 0.0010 | 0.0005 |
| MostPopular | 0.0132 | 0.0233 | 0.0254 |
| ItemKNN | 0.0891 | 0.0762 | 0.0732 |
| ItemKNN(k=50) | 0.0872 | 0.0736 | 0.0719 |

![%ΔMedian por grupo, split temporal](figures/fig9_delta_por_grupo_temporal.png)

Los grupos por tercil están confundidos con el largo del historial; la lectura controlada está en [`stratified.md`](stratified.md) (F13.1).
