# Trabajos relacionados: medición y mitigación del sesgo de popularidad

Entregable de **F0.1** ([#9](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/9)). Mapa de los
trabajos que citan a Lesota et al. (2021) y de los que miden o mitigan el sesgo de popularidad de forma
relevante para este proyecto. Preparado el 2026-11-05.

Cómo se armó. Se partió de búsquedas web y de las listas de referencias de cada paper. Los datos de cada fila
se sacaron del texto del paper (PDF del autor, arXiv o editor). La columna "Cita a Lesota" se verificó en la
lista de referencias. Lo que no se pudo verificar dice **no verificado** y debe revisarse antes de citarlo en el
informe. La lista de trabajos que citan a Lesota **no es exhaustiva**: Semantic Scholar, DBLP y ACM bloquearon
el acceso automático.

Complementa a [`evaluacion_sesgo_popularidad.md`](evaluacion_sesgo_popularidad.md) (Steck 2011, Bellogín et
al. 2017, Yang et al. 2018, base de ADR-009) y a [`sequential_baselines.md`](sequential_baselines.md) (elección
del encoder).

## Matriz

**A. Medición en música (el origen de nuestra métrica y de los grupos de usuario)**

| Paper | Cita a Lesota | Aporte | Modelos | Dataset | Métricas de sesgo | Relación con el proyecto |
|---|---|---|---|---|---|---|
| Lesota et al. (2021), RecSys | es el paper | Compara la popularidad del historial con la de lo recomendado, por usuario, y la distribución por género | RAND, POP, ItemKNN, SLIM, ALS, BPR, VAE | LFM-2b-DemoBias (19.972 usuarios) | %ΔMean, %ΔMedian, %ΔVariance, %ΔSkew, %ΔKurtosis, KL, Kendall τ | Base de %ΔMedian. ItemKNN es el menos sesgado y POP y VAE los más. **Agrupa por género, no por mainstreaminess** |
| Kowald, Schedl y Lex (2020), ECIR | no (es anterior) | Reproduce el estudio de sesgo de Abdollahpouri en música con grupos por mainstreaminess | Random, MostPopular, UserItemAvg, UserKNN, UserKNNAvg, NMF | LFM-1b (3.000 usuarios) | GAP, ΔGAP, MAE | **Origen de nuestros grupos niche/middle/mainstream.** El grupo de nicho recibe el peor error |
| Kowald, Mayr, Schedl y Lex (2023), arXiv 2303.00400 | sí | Relaciona precisión, miscalibración y sesgo de popularidad por grupos de usuario en tres dominios | UserItemAvg, UserKNN, UserKNNAvg, NMF, Co-Clustering | Last.fm, MovieLens, MyAnimeList (3.000 usuarios c/u) | Miscalibración (KL de géneros), Popularity Lift (= ΔGAP), MAE | Terciles por popularidad en Last.fm. Advierte que la **escucha repetida** distorsiona las métricas en Last.fm (ver ADR-002) |
| Lesota et al. (2023), SIGIR | sí | Contrasta la miscalibración de popularidad calculada con la que perciben los usuarios | ItemKNN, SLIM, MultVAE, Genre-MostPop, Genre-LeastPop | LFM-2b (18.000 usuarios) + estudio con 56 personas | Miscalibración (JSD sobre popular / promedio / impopular) | Continuación directa de Lesota 2021. La métrica computacional se correlaciona moderadamente con la percepción (ρ ≈ 0,44) |

**B. Origen de las métricas de lista (APLT, ARP, UPD) y calibración**

| Paper | Cita a Lesota | Aporte | Modelos | Dataset | Métricas de sesgo | Relación con el proyecto |
|---|---|---|---|---|---|---|
| Abdollahpouri, Burke y Mobasher (2019), FLAIRS | no (es anterior) | Re-ranking personalizado tipo xQuAD para exponer la cola larga | RankALS + xQuAD (Binary y Smooth) | MovieLens 1M, Epinions | **ARP, APLT, ACLT**, NDCG | **Origen de APLT y ARP** (F4.1). Recomienda reportar las métricas juntas |
| Abdollahpouri et al. (2021), UMAP | no (simultáneo) | Evalúa el sesgo desde el usuario y propone Calibrated Popularity (CP) | RankALS + RG, DM, FA*IR, XQ, CP | LFM-1b (2.697 usuarios), MovieLens 1M | ARP, Aggregate Diversity, Gini, **UPD** (JSD sobre head / mid / tail) | El grupo de nicho es el más afectado. CP calibra la lista al perfil del usuario, la misma lógica que nuestra recompensa |
| Klimashevskaia, Jannach, Elahi y Trattner (2024), UMUAI (survey) | sí (en el texto) | Revisión de 123 papers: definiciones, métricas y taxonomía de mitigaciones | n. a. | Mayoritariamente MovieLens | Catálogo de métricas: ARP, GAP, APLT, ACLT, Popularity Lift, Miscalibración, UPD, Gini, Coverage, entre otras | Justifica nuestra suite de F4. In-processing es la categoría de mitigación más común. Predomina la evaluación offline |

**C. Mitigación en música o con nuestro encoder**

| Paper | Cita a Lesota | Aporte | Modelos | Dataset | Métricas de sesgo | Relación con el proyecto |
|---|---|---|---|---|---|---|
| Ungruh et al. (2024), RecSys | sí | Prueba dos mitigaciones con usuarios reales | RankALS + CP (λ = 0,99) y FA*IR (p = 0,98), re-ranking | LFM-2b + Spotify API, 40 participantes | Popularidad media y mediana, ratios head/mid/tail, Popularity Lift, UPD | Ninguna mitigación cambia significativamente la satisfacción. FA*IR baja la popularidad percibida. Es un baseline post-processing frente a nuestro enfoque in-processing |
| Pembek, Klenitskiy, Savchenko y Vasilev (2026), CIKM (según arXiv 2610.17823) | no (en el texto visible) | Pérdida con un prior de popularidad (PR-entmax) para modelos secuenciales | **SASRec**, GRU4Rec | ML-1M, Tmall, **Yambda-50M y Zvuk (música)**, Yoochoose | Coverage@k, Novelty/Surprisal@k, NDCG@10/100 | Mismo encoder y dominio. Competidor in-processing sin RL. Cifras **no verificadas** |

**D. Mitigación con aprendizaje reforzado (lo más cercano a SQN)**

| Paper | Cita a Lesota | Aporte | Modelos | Dataset | Métricas de sesgo | Relación con el proyecto |
|---|---|---|---|---|---|---|
| Shi et al. (2023), ACM TOIS 42(2) (DNaIR) | **no** (verificado en el PDF) | Agente DQN offline con recompensa R = r_rel + β·ψ_a·r_nov, donde r_nov = 1/log(pop) y ψ_a es una calidad latente bayesiana del ítem | DNaIR vs ItemPop, ItemCF, DIN, C²UCB, MF-IPS, DICE, FCPO | MovieLens-20M, Netflix, KuaiRec, Virtual-Taobao | Novelty, Coverage, Interdiv, ILS (con Precision y NDCG) | Recompensa contra la popularidad, pero **absoluta** (premia cualquier ítem impopular). La nuestra es **relativa al perfil**. La calidad ψ_a evita premiar cola larga irrelevante y mejora la precisión en su ablación |
| Lu et al. (2026), AAAI (LHRL), arXiv 2511.16248 | no verificado | RL jerárquico (PPO) con recompensa de clic, de ciclo de vida del ítem y de fairness | LHRL vs CQL, BCQ, DORL, **SQN**, DDPG, TD3, MOFIR, SAC4IR, **DNaIR**, FCPO | KuaiRec, KuaiRand (simulador KuaiSim) | Diferencia absoluta de exposición entre populares (top 20%) y cola | **Usa SQN y DNaIR como baselines.** Solo evalúa en simulador |

**Pendientes de verificar.** Elias los encontró en F0.2 y los anotó como leídos solo en resumen
([`sequential_baselines.md`](sequential_baselines.md)). Son de música y modelos secuenciales, así que conviene
leerlos antes del paper final.

- *Enhancing Sequential Music Recommendation with Personalized Popularity Awareness* (2024),
  [arXiv:2409.04329](https://arxiv.org/abs/2409.04329). SASRec en Last.fm-1K con popularidad personalizada.
- *Exploring Popularity Bias in Session-based Recommendation* (2023),
  [arXiv:2312.07855](https://arxiv.org/abs/2312.07855). GRU4Rec en un dataset de música estratificado por
  popularidad.

## Prácticas recurrentes, posibles baselines y métricas

Los trabajos en música **miden** el sesgo comparando, usuario a usuario, la popularidad de lo que ya escucha
con la de lo que recibe (%ΔMedian, ΔGAP, UPD o miscalibración) y lo cortan por **grupos de usuario**
(mainstreaminess o género). El hallazgo se repite: los usuarios de nicho reciben peor calidad y más
desplazamiento, y las métricas agregadas lo esconden. Las métricas de lista más usadas son ARP, APLT,
Coverage, Gini y Novelty, casi siempre junto a nDCG o Precision, que es lo que ya cubre nuestra suite (F4).
Para **mitigar**, en música predomina el re-ranking post-processing (Calibrated Popularity, FA*IR, xQuAD),
mientras que el in-processing usa pérdidas con un prior de popularidad (PR-entmax) o RL con recompensas que
premian la novedad (DNaIR, LHRL). El riesgo que todos discuten es empujar cola larga irrelevante: DNaIR lo
controla con una calidad del ítem dentro de la recompensa y Abdollahpouri lo hace calibrando al perfil.
Como **baselines** posibles para la etapa final quedan Calibrated Popularity aplicado sobre el Top-K de SASRec
(post-processing, simple y usado en música) y, como referencia conceptual, DNaIR (RL con recompensa absoluta).
Como **métricas** adicionales, UPD o la miscalibración de Lesota (2023) medirían la calibración al perfil
directamente, y ADR-009 ya propone el acierto por grupo de popularidad y el nDCG con pesos IPS. Lo que
distingue a este proyecto es la combinación de **SQN** (la cabeza supervisada protege la relevancia), una
**recompensa relativa al perfil de cada usuario** y un **protocolo temporal** sobre Music4All-Onion.

**Diferencias con Lesota et al. (2021) que hay que declarar en el informe.** Medimos como Lesota
(%ΔMedian por usuario, agregado con la mediana) pero agrupamos como Kowald et al. (2020), por mainstreaminess y
no por género, y con listas Top-10 bajo un split temporal.

## Fuentes

- Lesota, O., Melchiorre, A., Rekabsaz, N., Brandl, S., Kowald, D., Lex, E. y Schedl, M. (2021). Analyzing
  Item Popularity Bias of Music Recommender Systems: Are Different Genders Equally Affected? *RecSys '21*,
  601–606. [PDF](https://domkowald.github.io/documents/2021recsys_bias.pdf) ·
  [arXiv:2108.06973](https://arxiv.org/abs/2108.06973)
- Kowald, D., Schedl, M. y Lex, E. (2020). The Unfairness of Popularity Bias in Music Recommendation: A
  Reproducibility Study. *ECIR 2020*. [arXiv:1912.04696](https://arxiv.org/abs/1912.04696)
- Kowald, Mayr, Schedl y Lex (2023). A Study on Accuracy, Miscalibration, and Popularity Bias
  in Recommendations. [arXiv:2303.00400](https://arxiv.org/abs/2303.00400)
- Lesota, O., Escobedo, G., Deldjoo, Y., Ferwerda, B., Kopeinik, S., Lex, E., Rekabsaz, N. y Schedl, M.
  (2023). Computational Versus Perceived Popularity Miscalibration in Recommender Systems. *SIGIR '23*.
  [PDF](https://navid-rekabsaz.github.io/papers/SIGIR_2023__Computational_Versus_Perceived_Popularity_Miscalibration_in_Recommender_Systems.pdf)
- Abdollahpouri, H., Burke, R. y Mobasher, B. (2019). Managing Popularity Bias in Recommender Systems with
  Personalized Re-ranking. *FLAIRS-32*. [arXiv:1901.07555](https://arxiv.org/abs/1901.07555)
- Abdollahpouri, H., Mansoury, M., Burke, R., Mobasher, B. y Malthouse, E. (2021). User-centered Evaluation
  of Popularity Bias in Recommender Systems. *UMAP '21*. [arXiv:2103.06364](https://arxiv.org/abs/2103.06364)
- Klimashevskaia, A., Jannach, D., Elahi, M. y Trattner, C. (2024). A survey on popularity bias in
  recommender systems. *User Modeling and User-Adapted Interaction*.
  [doi:10.1007/s11257-024-09406-0](https://link.springer.com/article/10.1007/s11257-024-09406-0) ·
  [arXiv:2308.01118](https://arxiv.org/abs/2308.01118)
- Ungruh, R., Dinnissen, K., Volk, A., Pera, M. S. y Hauptmann, H. (2024). Putting Popularity Bias Mitigation
  to the Test: A User-Centric Evaluation in Music Recommenders. *RecSys '24*.
  [doi:10.1145/3640457.3688102](https://dl.acm.org/doi/10.1145/3640457.3688102)
- Pembek, Klenitskiy, Savchenko y Vasilev (2026). Mitigating Popularity Bias in Sequential
  Recommendations with Sparse Prior-Regularized Objective. [arXiv:2610.17823](https://arxiv.org/abs/2610.17823)
- Shi, X., Liu, Q., Xie, H., Wu, D., Peng, B., Shang, M. y Lian, D. (2023). Relieving Popularity Bias in
  Interactive Recommendation: A Diversity-Novelty-Aware Reinforcement Learning Approach. *ACM TOIS* 42(2),
  art. 52. [doi:10.1145/3618107](https://doi.org/10.1145/3618107) ·
  [código](https://github.com/shixiaoyu0216/DNaIR)
- Lu, Shi, Xie, Xia, Gong y Shang (2026). Revisiting Fairness-aware Interactive Recommendation: Item Lifecycle as a Control Knob.
  *AAAI 2026*. [arXiv:2511.16248](https://arxiv.org/abs/2511.16248)
