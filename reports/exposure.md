# Exposición del catálogo: APLT, Coverage y Gini (F4.1, F4.2)

_Generado por `src/report/exposure.py` (k=10) desde las listas Top-K persistidas (F3.1). Todas las cifras salen del código._

## Qué mide cada columna

- **APLT@10**: fracción promedio del Top-10 que es cola larga (grupos `tail`, calculados solo con train). Más alto = más cola.
- **Coverage@10**: fracción del catálogo completo que aparece en al menos una lista. Más alto = el modelo abre más el catálogo.
- **Gini@10**: concentración de la exposición entre todos los ítems del catálogo. 0 = todos se recomiendan lo mismo, cerca de 1 = unos pocos acaparan las listas.

Coverage y Gini dependen de cuántas listas hay: solo se comparan entre modelos evaluados sobre los mismos usuarios (misma columna `usuarios`).

## Corte test

Catálogo: 56,512 ítems, de los cuales 40,529 son cola larga (71.7%).

| Modelo | APLT@10 | Coverage@10 | Gini@10 | ítems recomendados | usuarios |
|---|---|---|---|---|---|
| ItemKNN | 0.099 | 48.53% | 0.875 | 27,424 | 115,779 |
| ItemKNN(k=50) | 0.111 | 49.42% | 0.870 | 27,930 | 115,779 |
| MostPopular | 0.000 | 0.21% | 1.000 | 120 | 115,779 |
| Random | 0.721 | 100.00% | 0.124 | 56,512 | 115,779 |
| SASRec | 0.219 | 77.07% | 0.762 | 43,554 | 115,779 |
| SQN | 0.213 | 74.34% | 0.767 | 42,011 | 115,779 |

## Corte val

Catálogo: 56,512 ítems, de los cuales 40,529 son cola larga (71.7%).

| Modelo | APLT@10 | Coverage@10 | Gini@10 | ítems recomendados | usuarios |
|---|---|---|---|---|---|
| ItemKNN | 0.100 | 48.75% | 0.873 | 27,547 | 115,779 |
| ItemKNN(k=50) | 0.112 | 49.70% | 0.868 | 28,084 | 115,779 |
| MostPopular | 0.000 | 0.19% | 1.000 | 110 | 115,779 |
| Random | 0.721 | 100.00% | 0.124 | 56,512 | 115,779 |
| SASRec | 0.202 | 74.83% | 0.773 | 42,289 | 115,779 |
| SQN_eval | 0.198 | 73.06% | 0.775 | 41,287 | 115,779 |

Se omitieron 38 corridas que no evalúan a todos los usuarios del corte (entrenamiento o búsqueda de hiperparámetros).

