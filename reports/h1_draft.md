# H1 — Sesgo de popularidad en recomendación musical

> **BORRADOR.** Generado por `src/report/h1_draft.py`; pensado para editarse, no para entregarse tal cual. Toda cifra proviene del pipeline ejecutado con `python run_h1.py` (seed=42).

## 1. Problema y motivación

Los sistemas de recomendación musical tienden a concentrar sus recomendaciones en un puñado de ítems muy escuchados. Ese fenómeno —*popularity bias*— no es solo una curiosidad estadística: degrada la experiencia de los usuarios cuyo gusto vive en la cola larga, reduce la diversidad de lo que se consume y realimenta el propio sesgo, porque lo recomendado se vuelve lo escuchado y lo escuchado vuelve a ser lo recomendado.

Lesota et al. (2021) estudian precisamente esto en música, y aportan el enfoque que tomamos prestado: no basta con mirar cuán populares son las recomendaciones en abstracto, hay que compararlas **con el perfil de cada usuario**. Un mismo ítem puede ser un desvío enorme para alguien de nicho y perfectamente normal para alguien mainstream. De ahí que midamos un *desplazamiento* relativo y no un nivel absoluto.

En nuestros datos el problema es visible antes de entrenar nada: el 10% de ítems más escuchados concentra el **50.1%** de las reproducciones.

## 2. Objetivos y preguntas de investigación

Objetivo general: caracterizar cuánto sesgo de popularidad introducen modelos de recomendación estándar en un dataset musical a gran escala, y evaluar simultáneamente calidad y sesgo para dejar planteada una mitigación.

- **RQ1.** ¿Cuánto popularity bias presentan Random, MostPopular e ItemKNN?
- **RQ2.** ¿Qué relación existe entre calidad de recomendación y popularity bias?
- **RQ2b.** ¿Afecta el sesgo de forma distinta a usuarios niche, middle y mainstream?
- **RQ3 (Midterm, no abordada aquí).** ¿Puede una variante de Self-Supervised Q-learning con una recompensa sensible al sesgo reducirlo manteniendo calidad competitiva?

## 3. Datos

Usamos **Music4All-Onion (Moscati et al., CIKM 2022)** (Zenodo 6609677, CC BY 4.0), que publica eventos de escucha de Last.fm sobre un catálogo de tracks con features multimodales.

| | |
|---|---|
| Usuarios | 119,140 |
| Tracks | 56,512 |
| Interacciones (pares únicos user-track) | 50,016,042 |
| Escuchas totales | 252,984,396 |
| Densidad | 0.743% |
| Usuarios evaluables (≥5 ítems) | 115,780 |

Dos propiedades hacen a este dataset adecuado para la pregunta. Primero, trae un **play count explícito** por par usuario-track: no hay que inferir cuántas veces se escuchó algo. Verificamos que la suma de esa columna (252,984,396) coincide exactamente con el número de eventos individuales del archivo de timestamps, de modo que ambos archivos son consistentes. Segundo, trae el **timestamp de cada escucha**, lo que habilita la extensión secuencial que proponemos para el Midterm.

Lo que *no* trae: país, edad ni género del usuario, ni identificador de artista. Por eso no replicamos el eje de género de Lesota et al.; nuestro corte de usuarios es conductual.

## 4. Análisis descriptivo

La actividad por usuario es muy desigual: mediana de **150** ítems distintos en train, p25 47, p75 441 y un máximo de 9,815. La popularidad de los ítems lo es aún más: el top 1% concentra 13.7% de las escuchas y el top 10%, 50.1%.

![Actividad por usuario](figures/fig1_interacciones_por_usuario.png)

![Long tail](figures/fig2_long_tail.png)

El detalle completo —nulos, duplicados, contraste contra las cifras oficiales del dataset, distribuciones y umbrales— está en `reports/data_analysis.md`.

## 5. Cómo medimos el sesgo

**Partición.** 80/20 por usuario, seed fija y guardada en disco para que todo el equipo trabaje sobre exactamente los mismos datos. El orden importa: primero se parte, después se calcula popularidad **solo sobre train**. Ninguna estadística de popularidad, ni los perfiles de usuario, ni la segmentación en terciles tocan el conjunto de test.

**Popularidad.** `P(i)` = suma de reproducciones del ítem *i* en train (`play_count`), la misma definición que usa Lesota et al. Guardamos además `unique_user_count` para repetir el análisis como chequeo de robustez.

**Métrica principal: %ΔMedian.** Para cada usuario *u* comparamos la popularidad típica de lo que ya escucha con la de lo que el modelo le ofrece:

```
history_median(u)     = mediana de P(i) sobre los ítems de u en train
recommended_median(u) = mediana de P(i) sobre su lista recomendada

                        recommended_median(u) - history_median(u)
ΔMedian(u) = 100 * ---------------------------------------------
                                history_median(u)
```

Positivo significa que el modelo recomienda más popular que el perfil del usuario; cero, que va en línea con él; negativo, menos popular. Agregamos con la **mediana** de ΔMedian(u) entre usuarios, porque la distribución tiene cola derecha larga y la media la distorsiona; reportamos igualmente media, p25 y p75.

**Métrica secundaria: ARP@10**, la popularidad media de la lista recomendada. Es una magnitud absoluta, no relativa al usuario, así que acompaña a %ΔMedian pero no la reemplaza.

**Calidad: nDCG@10 y Recall@10**, con relevancia binaria sobre los ítems de test y ranking sobre todo el catálogo (56,512 ítems) menos lo visto en train. Sin muestreo de negativos: los valores absolutos son bajos por construcción y lo informativo es la comparación.

## 6. Modelos base

Los tres comparten interfaz (`fit` / `recommend`) y ninguno recomienda ítems ya vistos en train.

- **Random.** k ítems no vistos, uniformemente al azar, con seed reproducible. Es el piso de calidad y, en un catálogo dominado por la cola, también un referente de 'sin sesgo hacia lo popular'.
- **MostPopular.** Ranking global por `P(i)`. Funciona como sanity check: si el pipeline de sesgo está bien, este modelo tiene que mostrar el mayor desplazamiento.
- **ItemKNN.** Filtrado colaborativo ítem-ítem, similitud coseno con shrinkage (Bell & Koren), 100 vecinos. Sin búsqueda de hiperparámetros: una configuración razonable y una segunda (50 vecinos) solo para comprobar que la conclusión no depende de ese número. **El catálogo no se filtra por popularidad**, porque recortarlo a los ítems más escuchados sesgaría el modelo hacia la cabeza por construcción y haría circular la RQ1.

## 7. Resultados iniciales — RESULTADOS OBSERVADOS

| Modelo | nDCG@10 | Recall@10 | Mediana %ΔMedian | ARP@10 |
|---|---|---|---|---|
| Random | 0.0016 | 0.00017 | -81% | 3,522 |
| MostPopular | 0.0481 | 0.00702 | +1,476% | 139,131 |
| ItemKNN | 0.4723 | 0.11427 | +64% | 22,616 |

![Calidad frente a sesgo](figures/fig3_accuracy_vs_bias.png)

![%ΔMedian por grupo](figures/fig4_delta_por_grupo.png)

**RQ1.** Los tres modelos se separan nítidamente: Random -81%, MostPopular +1,476%, ItemKNN +64%. Que Random quede por debajo de cero no es un error: muestrear uniformemente un catálogo con cola larga produce ítems bastante menos populares que los que la gente escucha de verdad. MostPopular, en el otro extremo, ofrece ítems con una popularidad mediana 16 veces la del perfil del usuario, que es el comportamiento que esperábamos del sanity check.

**RQ2. El hallazgo más interesante de H1 es que no hay un compromiso simple.** Ordenados por calidad: Random (0.0016, -81%) → MostPopular (0.0481, +1,476%) → ItemKNN (0.4723, +64%). El sesgo no crece de forma monótona con la calidad.
El caso decisivo es ItemKNN frente a MostPopular: ItemKNN alcanza 10 veces el nDCG de MostPopular y al mismo tiempo un desplazamiento de popularidad 23 veces menor (+64% contra +1,476%). Dicho de otro modo, **ItemKNN domina a MostPopular en los dos ejes a la vez**: en este dataset acertar no obliga a recomendar lo más popular.
Esto no significa que el sesgo desaparezca. MostPopular y ItemKNN siguen recomendando por encima del perfil del usuario, y el único modelo que baja de 0% es el que no tiene prácticamente calidad alguna (Random, nDCG 0.00156). La lectura razonable es que el compromiso aprieta cerca del extremo de sesgo nulo, pero entre esos extremos hay margen para mejorar el sesgo sin pagar calidad — y ese margen es justamente donde proponemos intervenir en el Midterm. **Son tres puntos, no una curva.**

**RQ2b.** El desplazamiento no se reparte igual entre usuarios; el detalle por tercil de mainstreaminess está en `reports/h1_results.md` y en la figura 4.

Una advertencia sobre la magnitud de los nDCG: el test es un 20% aleatorio de los ítems del propio usuario, así que un modelo colaborativo que aprende su perfil los encuentra con facilidad. El 0.472 de ItemKNN es alto por el protocolo, no comparable con cifras de otros trabajos bajo protocolos distintos.

## 8. Propuesta para el Midterm — HIPÓTESIS / TRABAJO FUTURO

> Nada de esta sección está implementado ni probado. Es la dirección que proponemos explorar.

Verificamos primero que los datos la permiten: hay **252,984,396 eventos con timestamp** de 119,140 usuarios, sin timestamps faltantes (0), ordenables por usuario. El diagnóstico completo, con su veredicto, está en `reports/rl_feasibility.md`.

Partiríamos del esquema SQN de Xin et al. (2020), que mantiene una cabeza de recomendación self-supervised y le añade una cabeza de Q-learning, de modo que el RL **complementa** el objetivo supervisado en lugar de reemplazarlo:

```
L_SQN = L_supervised + L_Q
```

La cabeza supervisada seguiría aprendiendo relevancia a partir de la secuencia observada. Nuestra contribución propuesta sería introducir en la cabeza Q una recompensa sensible al sesgo de popularidad. Una candidata inicial:

```
p_i        = log(1 + popularity(i))
m_u        = mediana de p_i sobre el historial de train del usuario u
r_bias(u,i) = -max(0, p_i - m_u)
```

La idea es penalizar solo el exceso: si el ítem recomendado tiene una popularidad parecida a la del perfil del usuario, el castigo es nulo; si es bastante más popular, crece. El logaritmo comprime una distribución con cola muy larga para que la penalización no quede dominada por un puñado de hits.

**Esta recompensa es una propuesta a estudiar, no un resultado.** No afirmamos que funcione. Entre otras cosas habría que decidir cómo combinarla con una recompensa de relevancia, con qué peso, y comprobar que no colapsa en recomendar cola larga irrelevante —que es justamente lo que hace Random, y ya sabemos qué calidad tiene. El plan de trabajo es: (i) reevaluar los baselines bajo split temporal, (ii) implementar el modelo secuencial base y su cabeza supervisada, (iii) añadir la cabeza Q con la recompensa de sesgo, (iv) comparar en el plano calidad–sesgo de la figura 3.

## 9. Limitaciones

1. **El catálogo ya viene filtrado.** Los 56,512 tracks son los que tienen features multimodales en el dataset, no el catálogo completo de Last.fm. La cola fría real es mucho más larga, así que nuestras cifras de concentración son una **cota inferior** del sesgo real.
2. **Sin metadatos de usuario** (país, edad, género): no podemos replicar el eje demográfico de Lesota et al. Los grupos niche/middle/mainstream son terciles relativos a esta población, no una definición absoluta de 'nicho'.
3. **Sin `artist_id`**: todo el análisis es a nivel de track.
4. **El split es aleatorio por usuario, no temporal.** Es adecuado para los modelos no secuenciales de H1, pero los resultados del Midterm requerirán reevaluar bajo protocolo temporal y no serán directamente comparables con esta tabla.
5. Los datos son scrobbles de Last.fm: registran lo que el usuario reprodujo, no recomendaciones que aceptó. La popularidad que medimos es consumo observado.
6. Una sola seed. No hay intervalos de confianza ni repeticiones.

## 10. Referencias

- Lesota, O., Melchiorre, A. B., Rekabsaz, N., Brandl, S., Kowald, D., Lex, E., & Schedl, M. (2021). *Analyzing Item Popularity Bias of Music Recommender Systems: Are Different Genders Equally Affected?* RecSys '21.
- Xin, X., Karatzoglou, A., Arapakis, I., & Jose, J. M. (2020). *Self-Supervised Reinforcement Learning for Recommender Systems.* SIGIR '20.
- Moscati, M., Parada-Cabaleiro, E., Deldjoo, Y., Zangerle, E., & Schedl, M. (2022). *Music4All-Onion — A Large-Scale Multi-faceted Content-Centric Music Recommendation Dataset.* CIKM '22.
- Bell, R. M., & Koren, Y. (2007). *Improved Neighborhood-based Collaborative Filtering.* KDD Cup and Workshop. (origen del término de shrinkage usado en ItemKNN)

