# Resultados iniciales H1 — baselines y popularity bias

_Generado por `src/report/h1_results.py` (seed=42, k=10). Todas las cifras provienen del código ejecutado._

## Protocolo

- Dataset: **Music4All-Onion (Moscati et al., CIKM 2022)**. Split 80/20 por usuario, seed 42.
- Popularidad `P(i)` = `play_count` del ítem **en train**.
- Ranking sobre todo el catálogo (56,512 ítems) menos lo visto en train (*all-unrated-items*, sin muestreo de negativos).
- Sobre la magnitud de los nDCG: el test es un 20% **aleatorio de los ítems del propio usuario**, así que un modelo colaborativo que aprende su perfil los recupera con facilidad y los valores salen altos. Son comparables entre sí bajo este protocolo, no con cifras de otros trabajos.
- 115,780 usuarios evaluados; relevancia binaria sobre sus ítems de test.
- Configuración de ItemKNN: ItemKNN(k=100, shrink=100), similitud coseno con shrinkage, catálogo completo (sin filtrar ítems por popularidad).

## Resultado central

| Modelo | nDCG@10 | Recall@10 | Median %ΔMedian | ARP@10 |
|---|---|---|---|---|
| Random | 0.0016 | 0.00017 | -81.4% | 3,522 |
| MostPopular | 0.0481 | 0.00702 | +1,476.0% | 139,131 |
| ItemKNN | 0.4723 | 0.11427 | +63.8% | 22,616 |

![Calidad frente a sesgo](figures/fig3_accuracy_vs_bias.png)

### Distribución de %ΔMedian entre usuarios

La mediana es la cifra principal; el resto describe la forma de la distribución.

| Modelo | Median %ΔMedian | Mean %ΔMedian | p25 %ΔMedian | p75 %ΔMedian | ΔMedian indefinido |
|---|---|---|---|---|---|
| Random | -81.4% | -74.7% | -88.8% | -69.1% | 0 |
| MostPopular | +1,476.0% | +1,793.1% | +1,045.6% | +2,113.8% | 0 |
| ItemKNN | +63.8% | +117.3% | +4.0% | +176.9% | 0 |

Usuarios con `history_median = 0` (ΔMedian indefinido): **0**. Ninguno: por construcción todo ítem del historial de train tiene al menos una escucha en train, así que su popularidad nunca es 0.

### Sensibilidad al número de vecinos

| Modelo | nDCG@10 | Recall@10 | Median %ΔMedian | ARP@10 |
|---|---|---|---|---|
| ItemKNN | 0.4723 | 0.11427 | +63.8% | 22,616 |
| ItemKNN(k=50) | 0.4826 | 0.11565 | +48.2% | 20,018 |

No se hizo búsqueda de hiperparámetros: son dos configuraciones razonables para ver si la conclusión depende de `k`.

## Sesgo por tipo de usuario (niche / middle / mainstream)

Terciles de `mainstreaminess` construidos **solo con train**. Test no interviene en la segmentación.

**nDCG@10**

| Grupo | Random | MostPopular | ItemKNN |
|---|---|---|---|
| niche | 0.0021 | 0.0371 | 0.5037 |
| middle | 0.0018 | 0.0569 | 0.5147 |
| mainstream | 0.0007 | 0.0504 | 0.3985 |

**Median %ΔMedian**

| Grupo | Random | MostPopular | ItemKNN |
|---|---|---|---|
| niche | -67.8% | +2,509.8% | +50.2% |
| middle | -81.4% | +1,477.6% | +71.4% |
| mainstream | -88.9% | +899.1% | +69.5% |

![%ΔMedian por grupo](figures/fig4_delta_por_grupo.png)

## Interpretación (RESULTADOS OBSERVADOS)

**RQ1 — ¿cuánto sesgo tiene cada modelo?** Los tres se separan con claridad: Random **-81%**, MostPopular **+1,476%**, ItemKNN **+64%**. Random queda por debajo de cero porque muestrea uniformemente un catálogo dominado por la cola: un ítem al azar es bastante menos popular que lo que la gente realmente escucha. MostPopular, en el otro extremo, ofrece ítems con una popularidad mediana 16 veces la del perfil del usuario — es el sanity check esperado del pipeline, y aparece sin haberlo forzado.

**RQ2 — ¿qué relación hay entre calidad y sesgo?** **No**, al menos no como un compromiso simple. Ordenados por calidad: Random (0.0016, -81%) → MostPopular (0.0481, +1,476%) → ItemKNN (0.4723, +64%). El sesgo **no** crece de forma monótona con la calidad.

El caso decisivo es ItemKNN frente a MostPopular: ItemKNN obtiene 10× el nDCG de MostPopular **y además** un desplazamiento de popularidad 23× menor (+64% contra +1,476%). Es decir, **ItemKNN domina a MostPopular en los dos ejes a la vez**: en este dataset recomendar bien no exige recomendar lo más popular, y la intuición de que acertar obliga a inflar la popularidad no se sostiene como regla general.

Dicho eso, el sesgo no desaparece: MostPopular y ItemKNN recomiendan por encima del perfil del usuario, y el único modelo que queda por debajo de 0% es el que no tiene prácticamente ninguna calidad (Random, nDCG 0.00156). La lectura razonable es que el compromiso existe cerca del extremo de sesgo nulo, pero la frontera entre esos extremos no es una recta: hay margen para mejorar el sesgo sin pagar calidad. **Son tres puntos, no una curva.**

La misma idea reaparece dentro de ItemKNN: bajar de 100 a 50 vecinos cambia el nDCG de 0.4723 a 0.4826 y el desplazamiento de +64% a +48%. No se hizo búsqueda de hiperparámetros, así que esto es una observación, no una conclusión sobre el valor óptimo.

**RQ2b — ¿afecta igual a todos los usuarios?** No, y el contraste entre modelos es lo interesante.

- **MostPopular castiga a los usuarios de nicho mucho más que al resto**: niche +2,510%, middle +1,478%, mainstream +899%. El desplazamiento cae de forma monótona al subir la mainstreaminess, y el grupo *niche* recibe un empuje 2.8 veces mayor que el *mainstream*. Es exactamente el patrón que motiva estudiar el sesgo por subgrupo y no solo en agregado: quien ya escucha lo popular casi no nota el modelo, quien no lo escucha es arrancado de su perfil.
- **ItemKNN reparte el desplazamiento de forma mucho más pareja**: niche +50%, middle +71%, mainstream +69% (rango de 21 puntos, frente a 1,611 en MostPopular). Curiosamente el grupo menos desplazado es *niche*.

Recordar que %ΔMedian es relativo al perfil de cada usuario: un valor mayor significa que el modelo lo aleja más de lo que ya escucha, no simplemente que recibe ítems populares. Los grupos son terciles de esta población, construidos solo con train.

## Qué NO muestran estos resultados (HIPÓTESIS / TRABAJO FUTURO)

- No se ha probado ninguna mitigación: no hay re-ranking, ni regularización, ni RL.
- Tres baselines no determinan la frontera calidad–sesgo alcanzable.
- Los nDCG absolutos dependen del protocolo (catálogo completo, 20% aleatorio como test) y no son comparables con cifras de otros papers bajo otros protocolos.
- El split es aleatorio por usuario, no temporal: estos números no dicen nada sobre desempeño secuencial.

