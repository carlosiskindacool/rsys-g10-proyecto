# Grupos de usuario controlando el largo del historial (F13.1)

_Generado por `src/report/stratified.py`. Insumo para corregir la lectura de RQ2b._

Los terciles niche/middle/mainstream se definen por la mediana de popularidad del historial de train. Esos grupos difieren también en el largo del historial, y el largo cambia por sí solo la calidad y el sesgo: comparar grupos sin controlarlo mezcla los dos efectos. Aquí cada usuario se ubica además en un quintil de largo de historial (Q1 = más corto) y los grupos se comparan dentro de cada quintil.

**Advertencia sobre MostPopular.** MostPopular recomienda casi la misma lista a todos, así que el numerador de %ΔMedian es casi constante, mientras que los grupos se definen justo por el denominador (la mediana del historial). Que el desplazamiento sea mayor para niche que para mainstream es una consecuencia de la definición, no un hallazgo sobre el modelo.

## H1 (split aleatorio)

Ítems distintos en train (mediana) por grupo: niche 173, middle 231, mainstream 98.

### Random

- nDCG@10 por grupo sin controlar: niche 0.0021, middle 0.0018, mainstream 0.0007 (brecha 0.0014). Dentro de un mismo quintil, la mayor brecha entre grupos es 0.0035.
- %ΔMedian: el orden mainstream > middle > niche se da en 0 de 5 quintiles.

**nDCG@10 medio**

| Quintil (ítems en train) | niche | middle | mainstream |
|---|---|---|---|
| Q1 (4–36) | 0.0001 | 0.0001 | 0.0001 |
| Q2 (36–96) | 0.0003 | 0.0003 | 0.0003 |
| Q3 (96–233) | 0.0007 | 0.0007 | 0.0006 |
| Q4 (233–544) | 0.0014 | 0.0017 | 0.0016 |
| Q5 (544–9,815) | 0.0062 | 0.0047 | 0.0027 |

**Mediana de %ΔMedian**

| Quintil (ítems en train) | niche | middle | mainstream |
|---|---|---|---|
| Q1 (4–36) | -61.2% | -81.0% | -90.7% |
| Q2 (36–96) | -66.8% | -81.2% | -89.4% |
| Q3 (96–233) | -68.5% | -81.4% | -88.3% |
| Q4 (233–544) | -70.2% | -81.6% | -87.7% |
| Q5 (544–9,815) | -70.3% | -81.6% | -86.6% |

### MostPopular

- nDCG@10 por grupo sin controlar: niche 0.0371, middle 0.0569, mainstream 0.0504 (brecha 0.0197). Dentro de un mismo quintil, la mayor brecha entre grupos es 0.0930.
- %ΔMedian: el orden mainstream > middle > niche se da en 0 de 5 quintiles.

**nDCG@10 medio**

| Quintil (ítems en train) | niche | middle | mainstream |
|---|---|---|---|
| Q1 (4–36) | 0.0021 | 0.0040 | 0.0108 |
| Q2 (36–96) | 0.0045 | 0.0098 | 0.0207 |
| Q3 (96–233) | 0.0105 | 0.0208 | 0.0472 |
| Q4 (233–544) | 0.0249 | 0.0485 | 0.0945 |
| Q5 (544–9,815) | 0.1071 | 0.1521 | 0.2001 |

**Mediana de %ΔMedian**

| Quintil (ítems en train) | niche | middle | mainstream |
|---|---|---|---|
| Q1 (4–36) | +3,050.9% | +1,550.5% | +756.6% |
| Q2 (36–96) | +2,621.5% | +1,513.7% | +867.7% |
| Q3 (96–233) | +2,457.0% | +1,490.6% | +928.7% |
| Q4 (233–544) | +2,363.0% | +1,468.6% | +964.3% |
| Q5 (544–9,815) | +2,281.5% | +1,410.8% | +951.1% |

### ItemKNN

- nDCG@10 por grupo sin controlar: niche 0.5037, middle 0.5147, mainstream 0.3985 (brecha 0.1162). Dentro de un mismo quintil, la mayor brecha entre grupos es 0.0291.
- %ΔMedian: el orden mainstream > middle > niche se da en 4 de 5 quintiles.

**nDCG@10 medio**

| Quintil (ítems en train) | niche | middle | mainstream |
|---|---|---|---|
| Q1 (4–36) | 0.2178 | 0.1921 | 0.1913 |
| Q2 (36–96) | 0.2874 | 0.2746 | 0.2773 |
| Q3 (96–233) | 0.4592 | 0.4478 | 0.4447 |
| Q4 (233–544) | 0.6392 | 0.6293 | 0.6337 |
| Q5 (544–9,815) | 0.8127 | 0.7844 | 0.7836 |

**Mediana de %ΔMedian**

| Quintil (ítems en train) | niche | middle | mainstream |
|---|---|---|---|
| Q1 (4–36) | +17.0% | +13.2% | +20.0% |
| Q2 (36–96) | +18.2% | +29.9% | +54.9% |
| Q3 (96–233) | +31.4% | +51.7% | +88.2% |
| Q4 (233–544) | +57.8% | +84.5% | +120.7% |
| Q5 (544–9,815) | +145.9% | +167.1% | +170.2% |

## Split temporal, corte test

Ítems distintos en train (mediana) por grupo: niche 152, middle 231, mainstream 102.

### Random

- nDCG@10 por grupo sin controlar: niche 0.0011, middle 0.0010, mainstream 0.0005 (brecha 0.0006). Dentro de un mismo quintil, la mayor brecha entre grupos es 0.0010.
- %ΔMedian: el orden mainstream > middle > niche se da en 0 de 5 quintiles.

**nDCG@10 medio**

| Quintil (ítems en train) | niche | middle | mainstream |
|---|---|---|---|
| Q1 (3–36) | 0.0001 | 0.0001 | 0.0001 |
| Q2 (36–96) | 0.0002 | 0.0001 | 0.0001 |
| Q3 (96–233) | 0.0004 | 0.0004 | 0.0003 |
| Q4 (233–544) | 0.0008 | 0.0009 | 0.0008 |
| Q5 (544–9,815) | 0.0031 | 0.0028 | 0.0022 |

**Mediana de %ΔMedian**

| Quintil (ítems en train) | niche | middle | mainstream |
|---|---|---|---|
| Q1 (3–36) | -66.0% | -84.5% | -92.4% |
| Q2 (36–96) | -71.2% | -84.6% | -91.1% |
| Q3 (96–233) | -72.8% | -84.7% | -90.3% |
| Q4 (233–544) | -74.8% | -84.7% | -89.9% |
| Q5 (544–9,815) | -75.6% | -84.8% | -89.3% |

### MostPopular

- nDCG@10 por grupo sin controlar: niche 0.0132, middle 0.0233, mainstream 0.0254 (brecha 0.0121). Dentro de un mismo quintil, la mayor brecha entre grupos es 0.0321.
- %ΔMedian: el orden mainstream > middle > niche se da en 0 de 5 quintiles.

**nDCG@10 medio**

| Quintil (ítems en train) | niche | middle | mainstream |
|---|---|---|---|
| Q1 (3–36) | 0.0028 | 0.0051 | 0.0092 |
| Q2 (36–96) | 0.0043 | 0.0073 | 0.0142 |
| Q3 (96–233) | 0.0071 | 0.0138 | 0.0258 |
| Q4 (233–544) | 0.0144 | 0.0275 | 0.0422 |
| Q5 (544–9,815) | 0.0322 | 0.0461 | 0.0642 |

**Mediana de %ΔMedian**

| Quintil (ítems en train) | niche | middle | mainstream |
|---|---|---|---|
| Q1 (3–36) | +2,885.5% | +1,387.4% | +664.4% |
| Q2 (36–96) | +2,448.6% | +1,356.3% | +763.0% |
| Q3 (96–233) | +2,273.3% | +1,340.2% | +816.3% |
| Q4 (233–544) | +2,169.2% | +1,320.0% | +851.7% |
| Q5 (544–9,815) | +2,074.8% | +1,265.7% | +835.2% |

### ItemKNN

- nDCG@10 por grupo sin controlar: niche 0.0891, middle 0.0762, mainstream 0.0732 (brecha 0.0159). Dentro de un mismo quintil, la mayor brecha entre grupos es 0.0220.
- %ΔMedian: el orden mainstream > middle > niche se da en 3 de 5 quintiles.

**nDCG@10 medio**

| Quintil (ítems en train) | niche | middle | mainstream |
|---|---|---|---|
| Q1 (3–36) | 0.1102 | 0.0881 | 0.0886 |
| Q2 (36–96) | 0.0694 | 0.0575 | 0.0618 |
| Q3 (96–233) | 0.0712 | 0.0639 | 0.0602 |
| Q4 (233–544) | 0.0815 | 0.0780 | 0.0807 |
| Q5 (544–9,815) | 0.0987 | 0.0903 | 0.0867 |

**Mediana de %ΔMedian**

| Quintil (ítems en train) | niche | middle | mainstream |
|---|---|---|---|
| Q1 (3–36) | +18.7% | +10.4% | +15.7% |
| Q2 (36–96) | +16.7% | +28.8% | +42.9% |
| Q3 (96–233) | +28.6% | +44.6% | +67.5% |
| Q4 (233–544) | +44.2% | +61.1% | +79.6% |
| Q5 (544–9,815) | +91.3% | +88.9% | +102.5% |
