# Evaluación de SASRec con todos los usuarios (F5.4)

_Generado por `src/report/sasrec_eval.py` (k=10). Protocolo: [ADR-007](../docs/decisions/ADR-007-protocolo-evaluacion.md). Todas las cifras salen del código._

## Protocolo

Los pesos de SASRec se ajustaron solo con train y en el corte `val` (F5.3, [`sasrec_hparams.md`](sasrec_hparams.md)); aquí solo se recargan. La entrada de cada usuario es todo lo que escuchó antes del corte (train en `val`, train + val en `test`); se rankea el catálogo completo menos lo ya escuchado; relevantes = descubrimientos del tramo. **115,779 usuarios**, los mismos que los baselines (`P(i)` y el historial de %ΔMedian, solo de train).

Checkpoint: `data/processed/runs/temporal/val/SASRec/model.pt` (md5 `da3dc5ff6306…`), mejor época 8 de F5.3. En F5.3 se midió nDCG@10 0.2049 sobre 5.000 usuarios de val; con todos los usuarios de val da 0.2030.

## Corte test (resultado oficial)

Se corre una sola vez, con la configuración ya cerrada en F5.3; no se usó para elegir nada.

| Modelo | nDCG@10 | Recall@10 | Median %ΔMedian | ARP@10 |
|---|---|---|---|---|
| Random | 0.0009 | 0.00019 | -84.6% | 3,171 |
| MostPopular | 0.0206 | 0.00707 | +1,322.4% | 123,887 |
| ItemKNN | 0.0795 | 0.05055 | +46.5% | 19,401 |
| SASRec | 0.1946 | 0.09428 | +8.6% | 16,824 |

## Corte val

| Modelo | nDCG@10 | Recall@10 | Median %ΔMedian | ARP@10 |
|---|---|---|---|---|
| Random | 0.0008 | 0.00016 | -84.6% | 3,177 |
| MostPopular | 0.0207 | 0.00673 | +1,328.3% | 124,387 |
| ItemKNN | 0.0881 | 0.05657 | +44.8% | 19,179 |
| SASRec | 0.2030 | 0.09904 | +12.9% | 17,179 |

## Por tercil de mainstreaminess (corte test)

**Median %ΔMedian**

| Modelo | niche | middle | mainstream |
|---|---|---|---|
| Random | -72.5% | -84.7% | -90.8% |
| MostPopular | +2,318.5% | +1,324.6% | +793.9% |
| ItemKNN | +38.0% | +51.2% | +50.5% |
| SASRec | +13.7% | +6.1% | +6.1% |

**nDCG@10**

| Modelo | niche | middle | mainstream |
|---|---|---|---|
| Random | 0.0011 | 0.0010 | 0.0005 |
| MostPopular | 0.0132 | 0.0233 | 0.0254 |
| ItemKNN | 0.0891 | 0.0762 | 0.0732 |
| SASRec | 0.1930 | 0.2039 | 0.1870 |

Los terciles están confundidos con el largo del historial; la lectura controlada está en [`stratified.md`](stratified.md) (F13.1); `python -m src.report.stratified` incluye a SASRec cuando existe su evaluación de test (necesita también las salidas de H1).

## Evolución del entrenamiento (F5.3)

![Pérdida de entrenamiento por paso](figures/fig10_sasrec_loss.png)

![nDCG@10 de validación por época](figures/fig11_sasrec_val_ndcg.png)

La pérdida baja en escalón al comienzo de cada época, un patrón típico de memorización de la muestra de entrenamiento (10,000 usuarios); el nDCG@10 de validación sube solo de 0.1913 a 0.2049 entre la primera y la mejor época. Es una lectura de las curvas, no una prueba: no se probó con más usuarios de entrenamiento.

## Límites

- **La brecha con ItemKNN es grande** y todavía no se analizó por tramo de historial; los tests de F5.2–F5.3 verifican que no hay fuga temporal, pero conviene ese análisis antes de citarla en el informe.
- Evaluación en `mps` en 18 s (test) y 19 s (val), cuando se calculó; si se reutilizó, el tiempo es el de la corrida original.
