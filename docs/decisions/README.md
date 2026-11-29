# Decisiones y ajustes del proyecto

Registro de lo que vamos decidiendo como equipo. Hay dos tipos de entrada:

- **ADR** (*Architecture Decision Record*): una decisión metodológica, en un archivo propio
  (`ADR-NNN-tema.md`), con contexto, decisión y consecuencias.
- **Bitácora**: los ajustes de organización y de plan, por fecha, al final de este README.

El plan completo está en [`planning/project_plan.yaml`](../../planning/project_plan.yaml) y en el
[Project de GitHub](https://github.com/users/eayaach/projects/5).
El [hilo lógico de investigación](../hilo_logico_investigacion.md) conecta las hipótesis y conclusiones
con la evidencia; se actualiza al obtener hallazgos importantes.

## Decisiones

| ADR | Tema | Estado | Tarea |
|---|---|---|---|
| [001](ADR-001-baseline-dl.md) | Encoder secuencial DL: **SASRec** | **Decidida** 2026-11-01 | F0.3 [#11](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/11) |
| [002](ADR-002-re-escuchas.md) | Re-escuchas: contexto sí, objetivo y evaluación solo de descubrimiento | **Decidida** 2026-11-01 | F1.3 [#15](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/15) |
| [003](ADR-003-sesiones.md) | Trayectorias continuas por usuario, sin cortes de sesión | **Decidida** 2026-11-01 | F1.4 [#16](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/16) |
| [004](ADR-004-canal-q.md) | Canal de influencia de la señal Q | Borrador para revisión del equipo (F7) | F7.4 [#47](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/47) |
| [005](ADR-005-timestamps.md) | Timestamps anómalos y desempate | **Decidida** 2026-11-01 | F1.2 [#13](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/13) |
| [006](ADR-006-split-temporal.md) | Split temporal por usuario sobre los descubrimientos (80/10/10) | **Decidida** 2026-11-01 | F1.5 [#17](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/17) |
| [007](ADR-007-protocolo-evaluacion.md) | Protocolo de evaluación: parámetros solo con train, entrada = todo lo previo al corte | **Decidida** 2026-11-01 | F3.1 [#26](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/26), F3.3 [#28](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/28) |
| [008](ADR-008-double-q-sqn.md) | Objetivo TD de SQN: Double Q del paper (dos redes alternadas), con el doble de épocas | **Decidida** 2026-11-04 | F6.3 [#42](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/42) (corrige F6.2) |
| [009](ADR-009-evaluacion-nicho.md) | Propuesta histórica de evaluación de nicho | Selección sustituida por ADR-010 | F4 / F8 |
| [010](ADR-010-reenfoque-cierre.md) | Pregunta original, métricas finales y re-ranking por mediana | Integrada en main (#128) | F4.5 #116 / F4.6 #117 / F12 #65 |
| [011](ADR-011-implementaciones-handoff.md) | GRU-CE, referencias SQN y contrato del re-ranking | Integrada en main (#130 vía #128) | #118 / #119 / #122 |
| [012](ADR-012-sac-xin.md) | SAC de Xin separado de SQN | Implementado/verificado; PR #131 | #124 |
| [013](ADR-013-sac-b-pilot.md) | Prepiloto B con presupuesto común | Ejecutado; comparación final pendiente | #125 (parcial) |

Los números 001–004 están reservados para las decisiones que el plan ya anticipa (sus issues apuntan a esos
nombres de archivo). Los enlaces de las pendientes funcionan cuando se escriba el ADR. Las decisiones nuevas
siguen desde 006.

## Pendientes para discutir

- ADR-004 (canal de la señal Q), que sale de F7. Con la cabeza Q solo en el codificador compartido, el SQN final
  recomienda ítems algo **más** populares que SASRec (bitácora del 2026-11-05): F7 tiene que decidir cómo usar Q
  en la recomendación si se quiere mitigar el sesgo.
- La selección de métricas de ADR-009 fue sustituida por el acuerdo con Elias en
  [ADR-010](ADR-010-reenfoque-cierre.md). F4.6 implementa calidad por regiones, magnitud y dirección
  del desajuste; no se incorpora nDCG ponderado/IPS. El diseño por usuario/grupo se mantiene.

## Bitácora

### 2026-11-05

**SQN final (F6.3) y F6.4 rehecho con el Double Q del paper**

Recompensa y γ fijados por el equipo: descubrir 1, re-escucha 2 (candidata B), γ 0,5, con el objetivo TD de
ADR-008. Cifras de [`reports/sqn_eval.md`](../../reports/sqn_eval.md) y
[`reports/sqn_stability_paper.md`](../../reports/sqn_stability_paper.md).

- **Modelo final** (10.000 usuarios, 20 épocas, mejor la 17ª, 5,4 h en `mps`). Reemplaza el checkpoint de F6.2 en
  `runs/temporal/val/SQN/`. Q estable: p99 1,26 × cota, −0,2 % en la última época, Q medio 3,2 frente a
  E[r]/(1−γ) ≈ 3,05.
- **Test (115.779 usuarios, una sola corrida):** nDCG@10 0,1961 frente a 0,1946 de SASRec (+0,8 %, IC 95 % por
  usuario [+0,0010, +0,0020]). ARP@10 +2,0 % (IC [+302, +372]); Median %ΔMedian +11,9 % frente a +8,6 %
  (+3,3 pp, dentro del ruido de semilla de 4,1 pp). Mismo signo en los tres terciles.
- **Lectura:** el SQN del paper no reduce el sesgo de popularidad frente a SASRec; si algo, lo sube. Es una
  semilla: el IC mide variación entre usuarios, no entre entrenamientos.
- **F6.4 rehecho** (1.000 usuarios, 10 épocas): pasan B, C y E; A degrada nDCG (−27 %) y D pasa la cota de Q
  (1,55 ×). Todas las candidatas suben la popularidad frente a SASRec, y en B–E casi todo viene de la **escala** (el
  placebo con las re-escuchas permutadas sube igual o más), no de qué transiciones se premian. El contenido solo se distingue
  del ruido de semilla (2 × sd = 8,1 pp) en A, y en dirección contraria a la buscada.
- **Para regenerar `reports/sqn_stability.md` (F6.4 original):** su comprobación del piso de L_Q leía el SQN
  versionado de F6.2, que ya no está; al regenerarlo ese párrafo desaparece. Los pesos de F6.2 siguen en el commit
  `746859d`.

**Lectura de F6 para F7–F10 (hallazgos a tener presentes)**

Interpretación de los resultados anteriores. Las cifras salen de los mismos reportes; lo marcado como hipótesis
no está medido.

- **Qué quedó establecido**
  - **El Double Q del paper estabiliza Q.** La inestabilidad de F6.4 venía de la copia sincronizada de F6.2,
    no de la recompensa. Cuesta el doble de épocas: 5,4 h por semilla con 10.000 usuarios.
  - **Agregar RL no degrada la calidad.** nDCG@10 +0,8 % en test frente a SASRec. Con una semilla, y con
    diferencias de ~2 % entre configuraciones en F5.3, la lectura justa es "no pierde", no "es mejor".
  - **Agregar RL sube un poco el sesgo de popularidad.** Pasa en test (+2 % de ARP@10, +3,3 pp de
    %ΔMedian), en los tres terciles y en todas las candidatas de F6.4 rehecho. Cada cifra por separado está
    dentro del ruido de semilla, pero todas apuntan en la misma dirección.
- **Lo que mueve el sesgo es la escala de la recompensa, no su contenido.** El placebo (misma media y varianza,
  re-escuchas permutadas) sube la popularidad igual o más que la candidata: B +21,0 pp por escala y −7,1 pp por
  contenido. Entrenar una cabeza Q con recompensa positiva empuja el codificador hacia lo popular.
- **El contenido de B ya apunta en la dirección anti-sesgo** (−7,1 pp frente a su placebo), sin penalización
  explícita. Todavía no se distingue del ruido (2 × sd = 8,1 pp).
- **La señal Q llega débil al Top-K.** Frente a su placebo, B, C y E cambian el 35–43 % del top-10, menos que
  dos semillas de SASRec (58 %).
  - Solo A, con una recompensa grande, supera ese ruido: cambia el 73 % del top-10, pero pierde 27 % de nDCG
    y se vuelve mucho más popular.
  - Lectura preliminar para F7.4 y ADR-004: hoy Q actúa más como regularizador del codificador que como señal
    de ranking. El canal existe, pero responde al tamaño de la recompensa más que a lo que premia.
- **Hipótesis del mecanismo, por verificar en F7.1 y F7.3.** El objetivo TD toma el máximo de Q(s', ·) sobre
  todo el catálogo. Los ítems populares aparecen más como acción, así que sus Q están mejor estimados. Con
  recompensa positiva, valer mucho se parece a ser popular.
  - F7.1 lo confirma si Q se correlaciona positivamente con P(i).
  - F7.3 lo confirma si las representaciones del codificador se acercan a los ítems populares.
- **Consecuencias para lo que viene**
  - **F7.2.** Usar una recompensa artificial dirigida a la popularidad y verificar que el ranking se mueve en
    la dirección esperada a igual escala. Si no se puede sin perder calidad, eso apoya que Q actúe directo en
    el ranking (las variantes de F10) y responde la subpregunta de arquitectura.
  - **F8, escala contra contenido.** Una recompensa anti-sesgo de escala moderada puede no mover el Top-K, y
    una grande degrada nDCG.
    - Toda recompensa de F8 se compara con un placebo de igual media y varianza, y se reporta su escala.
    - Separar escala de contenido es lo que hace F9, que el plan pone después de F8. Conviene discutir si
      F9 va en paralelo; cambiar el orden del plan lo decide el equipo.
  - **F8, el signo.** Las recompensas de F8.2 penalizan, así que tienen media negativa e invierten el efecto de
    escala. Si bajan el sesgo, hay que separar si fue por su contenido o solo por el signo: un placebo de media
    cero lo responde barato.
  - **F8, semillas.** Los efectos buscados (3–7 pp) son del orden del ruido de semilla (sd 4,1 pp).
    - Primero se filtra con el protocolo de 1.000 usuarios.
    - Las finalistas se corren con 3–5 semillas y se comparan con el test pareado de F4.4.
  - **La línea base del sesgo.** Un SQN anti-sesgo tiene que superar a SASRec y al SQN de F6.3, que parte un poco
    más sesgado. Es el principio del plan (secuencial → SQN → SQN + recompensa): "agregar RL" por sí solo
    cuesta ~+2 % de popularidad.
  - **La evaluación.** Si F8 baja el sesgo, probablemente baje el nDCG medido contra un test sesgado hacia lo
    popular. Eso no es necesariamente malo si los ítems de nicho recomendados le gustarían al usuario, y hoy no
    tenemos cómo medirlo. Propuesta en [ADR-009](ADR-009-evaluacion-nicho.md).

### 2026-11-04

**Variantes del objetivo TD de SQN y ruido de semilla (seguimiento de F6.4, para F6.3)**

Todas las cifras salen de [`reports/sqn_td_variants.md`](../../reports/sqn_td_variants.md) (`python -m
src.report.sqn_td_variants`, mismo protocolo que F6.4, candidatas B y C). **No se elige la ruta:** la decide el
equipo en F6.3 (#42), y la que se adopte va en un ADR. Explicación visual en
[`docs/sqn_arquitectura.html`](../sqn_arquitectura.html).

- **Hallazgo: el Double Q de F6.2 no es el del paper.** F6.2 usa una copia congelada que se sincroniza cada 1.000
  pasos. El Algoritmo 1 de Xin et al. (2020) usa dos redes que aprenden y se alternan con una moneda, sin
  copiarse nunca. Justo después de cada copia la red que evalúa a\* es igual a la que lo eligió, y eso explica el
  escalón de Q en cada sincronización. Queda registrado como discrepancia D9 en `planning/project_plan.yaml`.
- **Se agregaron dos variantes opcionales** (`sequential.sqn.double_q` y `next_topk`). El valor por defecto
  sigue siendo F6.2, y las corridas existentes conservan su identidad.
  - `swap`: el Algoritmo 1 del paper (`DoubleSQN`, `SwapStep`).
  - `next_topk: 10`: a\* solo entre el top-10 de la cabeza supervisada en s', idea de discrete BCQ.
- **Resultado sobre Q** (la lectura se fijó en `td_study` antes de entrenar):
  - **paper:** solo esta variante frena el crecimiento. Q se aplana cerca de E[r]/(1−γ).
    - Con 5 épocas pierde 11–18 % de nDCG@10, porque cada red recibe la mitad de las actualizaciones.
    - Con 10 épocas queda a 3–4 % de SASRec y cumple las tres condiciones en B y C.
  - **top-10:** achica los escalones, pero Q sigue subiendo 12–15 % en la última época, y C queda sobre la cota.
- **Resultado sobre el ruido.** Con un par de semillas, el contenido de B y C parecía bajar %ΔMedian ~5 pp.
  - Se agregaron 4 semillas de SASRec y 2 permutaciones más del placebo. La regla se fijó antes de correrlas:
    |contenido| > 2 × sd de las semillas y la candidata fuera del rango de sus placebos.
  - La sd entre semillas resultó 4,1 pp, y el contenido vale −4,6 pp en B y −2,9 pp en C.
  - **No es distinguible del ruido en ninguna.** El top-10 cambia 41–48 % frente al placebo, contra 58,6 %
    entre dos semillas de SASRec.
- **Decisión (mismo día): se adopta la variante del paper.** Queda en [ADR-008](ADR-008-double-q-sqn.md).
  - `double_q: swap` pasa a ser el valor por defecto.
  - SQN se entrena con el doble de épocas y de paciencia que SASRec (`sequential.sqn.train`).
  - Los estudios de F6.4 y de variantes fijan F6.2 en su código, así que sus reportes no cambian.
  - Pendiente: reentrenar el SQN de 10.000 usuarios con el nuevo objetivo.
- **Responde la duda de la búsqueda de #99** (entrada siguiente): Q quedaba sobre la cota con γ = 0,5 incluso
  con p99. Es el sesgo de la copia sincronizada de F6.2, no la recompensa ni el poco entrenamiento. Por eso la
  elección de recompensa y γ se repite con el objetivo de ADR-008.
- **Implicancia para F6.3 y F7:** estabilizar Q no basta para que la recompensa mueva la recomendación. En el SQN
  la cabeza Q solo actúa a través del codificador compartido, y a esta escala no mueve el Top-K más que la
  semilla. Eso pesa en ADR-004 (canal de la señal Q).

**Estabilidad de SQN y candidatas de recompensa (F6.4, F6.4.1)**

Todas las cifras salen de [`reports/sqn_stability.md`](../../reports/sqn_stability.md) (`python -m
src.report.sqn_stability`, corte val, 1.000 usuarios, 5 épocas, una semilla). **No se elige la recompensa:** queda
para el equipo en F6.3.

- **Instrumentación:** `StabilityMonitor` (`src/models/sqn/monitor.py`) guarda en `history.json -> monitor`, cada
  25 pasos, la escala de Q, el error TD, L_s y L_Q por separado y las normas de gradiente por grupo. Cada 50 pasos
  agrega una sonda del gradiente de cada pérdida sobre el codificador compartido, con su coseno. Se configura en
  `sequential.sqn.monitor`. No cambia el entrenamiento: hay un test con dropout que da los mismos pesos.
- **Candidatas:** razón {5, 2} × escala {la de #98, máximo 1}, más una sin parte constante (A 1/5, B 1/2, C 0,2/1,
  D 0,5/1, E 0/1). El filtro (Q p99 ≤ 1,5 × cota y nDCG@10 ≥ 95 % de SASRec) se fijó en `config/data.yaml` antes
  de entrenar.
- **La escala de la recompensa es lo que daña.**
  - A pierde 20 % de nDCG@10 frente a SASRec. B a E quedan a ±1 %.
  - El piso de L_Q ≈ Var(r) = p(1−p)Δ² se confirma: en la corrida versionada de 10.000 usuarios la brecha de
    pérdida SQN − SASRec es 4,34 y el piso predicho, 4,0.
  - El placebo de A (mismas recompensas permutadas) también pierde 15 %, así que el daño viene de la escala y
    la varianza, no de qué se premia.
- **Q no converge en ninguna candidata.**
  - Q(s,a) medio sube en escalón en cada sincronización de la target (fig12), y los saltos no se achican: el
    cociente último / primer salto da 0,86–1,28, cuando con γ = 0,5 debería rondar 0,25. Los placebos saltan igual.
  - Por el filtro solo pasa B, pero porque en 5 épocas hubo 3 sincronizaciones. C, D y E fallan con Q p99 ≈ 2,15 ×
    cota y valores absolutos menores que los de B.
  - El crecimiento no lo corrige la recompensa: lo controlan γ y target_every, que siguen provisorios.
  - No se cambió el filtro después de ver los resultados. Queda para el equipo si F6.3 ajusta target_every / γ
    antes de elegir la recompensa, o junto con eso.
- **El Top-K de SASRec es muy sensible a la semilla.** Dos SASRec con semillas 42 y 43 comparten solo 41,5 % del
  top-10.
  - Con escala ≤ 2 (B a E), el SQN no se aleja de SASRec más que otra semilla. Además, el top-10 que cambia entre
    candidata y placebo (35–44 %) queda bajo el ruido de semilla (59 %).
  - Solo A cambia el Top-K más allá del ruido.
- **El aumento de popularidad del SQN frente a SASRec viene sobre todo de entrenar Q a esa escala, no de qué se
  premia.**
  - En A, %ΔMedian sube +57,7 pp: +51,5 aparecen ya con el placebo y +6,3 son del contenido.
  - En B a E, el placebo aporta entre +5 y +13 pp y el contenido entre −6 y +2,5 pp. El ruido de semilla es
    +2,7 pp.
  - Esto corrige la lectura de que la correlación re-escucha–popularidad explicaba el sesgo del SQN versionado:
    la correlación existe, pero explica poco.
  - Es una sola semilla por corrida. El ruido de ARP@10 (+14) seguramente está subestimado, así que los ✓ de esa
    columna son débiles.
- **Implicancia para r_bias (H1, F8.2):** si a escala ~1 el contenido de la recompensa apenas mueve el Top-K, un
  r_bias de escala parecida podría no moverlo tampoco. Subir la escala degrada nDCG@10 y agrega popularidad por el
  solo efecto de escala. Conviene medir r_bias contra su propio placebo con este mismo protocolo.

**Búsqueda de recompensa, γ y target_every lista (F6.3 parcial; aún no ejecutada)**

- `python -m src.report.sqn_hparams` (→ `reports/sqn_hparams.md`): un valor a la vez respecto de los provisorios
  (re-escucha {2, **5**, 10}, γ {**0,5**, 0,9}, `target_every` {200, **1000**, 3000}), arquitectura/lr/batch de F5.3,
  `sequential.sqn.search` en `config/data.yaml` (1.000 usuarios, 5 épocas, ~1 h en total), reanudable. Incluye SASRec
  con el mismo protocolo como referencia. No edita la configuración: quien la corre fija los valores en un PR.
- **Regla de elección (decidida antes de ver resultados): estabilidad y diferencias claras, no décimas de nDCG.** Con
  1.000 usuarios y una semilla las diferencias son pequeñas (en F5.3 las 11 configuraciones quedaron dentro de ~2 % de
  ruido). (1) Se descarta toda configuración que diverja o cuyo Q (de la acción tomada o el máximo del siguiente estado)
  supere `q_bound_tol` (1,5) × recompensa_max / (1 − γ), la cota teórica de Q. (2) Entre las estables, un valor distinto
  del de partida solo se adopta si mejora el nDCG@10 de val en más de `min_rel_diff` (5 %); si no, se conserva.
- **Ronda 1 (ejecutada, `reports/sqn_hparams_ronda1.md`, conservada):** ninguna configuración con γ = 0,5 pasó el
  criterio (el máximo de Q quedó entre 1,6 y 2,2 veces la cota), y la regla sin ajustar habría adoptado γ = 0,9, que
  empeora el nDCG@10 en 18 %: solo «pasaba» porque su cota es más holgada. Re-escucha 2 (la menor probada) fue la mejor
  en nDCG, en el borde de la grilla.
- **Ronda 2 (ajuste hecho después de ver la ronda 1, con los mismos umbrales):** la escala de Q se mide con el
  percentil 99 de |Q| (el máximo sobre 56.512 acciones sobreestima por construcción; el máximo sigue en la tabla),
  se agrega re-escucha 1, y cuando el valor de partida es inestable solo se adopta una alternativa estable si no
  empeora el nDCG@10 más del umbral (si no, la salida dice «REQUIERE DECISIÓN»). Las corridas de la ronda 1 se
  reutilizaron. Resultado en `reports/sqn_hparams.md`.
- **Lectura de los resultados (val, 1.000 usuarios, una semilla; SASRec con el mismo protocolo: 0,1550):**
  - La recompensa domina: nDCG@10 monótono decreciente con su tamaño (1: 0,1557; 2: 0,1536; 5: 0,1236; 10: 0,0402).
    Con 1 y 2 SQN iguala a SASRec; con 5 y 10, L_Q desplaza a L_s en el codificador compartido. 1 y 2 no se distinguen
    (1 %, dentro del ruido). Re-escucha 1 hace constante la recompensa y borra la distinción descubrir/re-escuchar de
    ADR-002, así que **2 es el candidato conservador**.
  - γ = 0,9 y `target_every` = 200 empeoran (−18 % y −12 %); `target_every` = 3000 mejora +5,3 %, en el umbral y
    dentro del ruido.
  - **Q sigue sobre la cota con γ = 0,5 incluso con p99** (p99/cota: 2,9 con recompensa 1; 1,9 con 2; 1,8 con 5; 1,6
    con 10). No sé si es sobreestimación por el máximo, poco entrenamiento (5 épocas, 1.000 usuarios) o un sesgo
    constante; la instrumentación de F6.4 debe aclararlo. Por eso **ningún valor queda fijado todavía**.
- **Hallazgo previo a la búsqueda:** con los pesos provisorios ya versionados (`SQN/model.pt`), Q ya supera la cota:
  sobre transiciones de train, Q(s,a) medio 10,7 y máximo 18,7; Q(s') máximo 23,1, contra una cota de 10 (γ = 0,5,
  recompensa máxima 5). Con la regla de arriba esa corrida contaría como **inestable** (sobreestimación del máximo
  sobre 56.512 acciones). No hay divergencia de la pérdida, pero la condición «sin escalas anómalas» de F6.3 hoy no se
  cumple con esos valores. La búsqueda debe decir si otra recompensa, γ o `target_every` lo corrige; F6.4 dará las curvas.

**Entrenamiento de SQN conectado (F6.3 parcial, valores PROVISORIOS)**

Para que otra persona pueda entrenar SQN mientras F6.4 (instrumentación) está en curso. F6.3 sigue
`in_progress`: los valores de abajo no son los definitivos y la comparación con SASRec no está hecha.

- **Conexión (cambio mínimo en F5.3, comportamiento por defecto idéntico):** `train_loop` recibe `loader_cls`
  (por defecto `TrainLoader`) y `SASRecRecommender` expone `model_cls`, `loss_name`, `train_extra` y
  `training_setup()`. `SQNRecommender` (`src/models/sqn/recommender.py`) los sobrescribe: modelo `SQN`,
  `RewardLoader` y `SQNStep`. Resuelve el pendiente anotado en F6.2. Comando: `python -m src.models.sqn.train`
  (guarda en `runs/temporal/val/SQN/`; `--limit`/`--max-epochs` para pruebas cortas).
- **Recompensa (`sequential.sqn.reward`):** `discover = 1` si el ítem se descubrió y no volvió a escucharse
  dentro de train, `relisten = 5` si sí (ADR-002; análogo a click 1 / compra 5 de Xin et al. 2020). Se calcula
  desde `relistens` sin peso extra en L_Q. Limitación: `relistens` cuenta todas las re-escuchas hasta el final de
  train, no solo las previas al siguiente descubrimiento.
- **γ = 0,5** (pedido). Con estas recompensas Q ≤ 5/(1-γ) = 10, y la red target se evalúa en `eval()`.
- **`target_every = 1000`.** Prueba corta, solo para descartar inestabilidad (1.000 usuarios, 3 épocas de 600
  pasos, una semilla): `every` 50 / 200 / 1000 no divergieron y dieron val nDCG@10 0,048 / 0,056 / 0,083. Es
  evidencia débil (corrida corta, dominada por el aprendizaje inicial de L_s, sin Q ni L_Q por separado, que
  llegan con F6.4); se elige 1000 por ser el más estable en principio (objetivo más quieto) y el mejor aquí.
  F6.3 debe revisarlo con la instrumentación de F6.4.
- **Corrida con valores provisorios y pesos versionados:** `python -m src.models.sqn.train` (10.000 usuarios,
  10 épocas, 164 min, sin divergencia). Mejor época 9: val nDCG@10 0,1910 y Recall@10 0,0941, contra 0,2049 y
  0,1031 de SASRec (mismos 5.000 usuarios de val). Pesos en `data/processed/runs/temporal/val/SQN/`
  (`model.pt`, `config.json`, `history.json`; excepción en `.gitignore`). **No son definitivos:** para cerrar F6.3
  faltan F6.4 (escala de Q, L_s y L_Q por separado), una búsqueda en val de recompensa y γ, y la tabla
  Sequential vs SQN.
- **Bug encontrado al conectar:** MPS no admite dropout en `scaled_dot_product_attention` sin gradiente, y el
  argmax online del estado siguiente se calculaba en modo `train`. Ahora se calcula en `eval()` (sin dropout),
  lo que además quita ruido a la elección de a\*. En CPU no se veía.

**SQN: cabezal Q, pérdida TD y paso de entrenamiento (F6.2)**

- `src/models/sqn/`: `SQN` hereda de `SASRec` y agrega `q_head` (lineal `d -> n_items`) sobre el mismo estado
  latente; arquitectura de `sequential.selected` (`sqn_from_config`). `forward`/`recommend` siguen usando la
  cabeza supervisada, así que el SQN se evalúa con el mismo adaptador y `evaluate` que el baseline.
- `td_loss` es una función aparte (Double Q-learning: la red online elige a\* fuera de `next_exclude`, la
  target lo evalúa; terminales con y = r). `sqn_step_loss` = `next_item_loss` (L_s, sin cambios) + `td_loss`
  (L_Q) sobre las claves de `TransitionLoader`. La recompensa no se define: el batch debe traer `reward`
  (F6.3). γ y la frecuencia de sincronización son argumentos de `SQNStep`, sin valor por defecto: se fijan en F6.3.
- **Decisión: el bucle se reutiliza con un `step_loss` con estado.** `SQNStep(online, gamma, every)` guarda la
  red target y un contador interno que la copia de la online cada `every` llamadas; cumple la firma
  `step_loss(model, batch)` que `train_loop` ya acepta (F5.3). Así la lógica del bucle (optimizador, validación,
  early stopping, checkpoint, divergencia) no se toca ni se duplica, y el estado de la red target vive en un
  objeto en vez de repartirse por el bucle.
- **Pendiente (resuelto en la entrada siguiente):** sin cambiar la lógica del bucle, `train_loop` aún construye
  un `TrainLoader` (sin `next_seq`, `done`, ...) y `SASRecRecommender.fit` construye un `SASRec`. Para entrenar
  SQN de punta a punta hace falta poder inyectar `TransitionLoader` (con `reward`) y la clase del modelo: dos
  puntos de extensión de una línea cada uno, que no se hicieron aquí para no tocar el código de F5.3.

**Transiciones offline (F6.1)**

- `TransitionLoader` (`src/models/sequential/data.py`) extiende `TrainLoader`: una transición por descubrimiento
  de train, con `seq/target/exclude` iguales y además `next_seq`, `next_exclude`, `done` y `relistens`.
  `s_{t+1}` es la ventana de los últimos W eventos antes del siguiente descubrimiento (incluye a_t y las
  re-escuchas de entremedio); el último descubrimiento de train de cada usuario es terminal (`done`, ventana
  y máscara vacías). `next_exclude` es el historial completo antes del siguiente descubrimiento: el `max` del
  objetivo TD de F6.2 se toma fuera de esa máscara.
- La recompensa **no** se define aquí (F6.3 fija los valores). `relistens` entrega el insumo: veces que el
  usuario volvió a escuchar a_t, contadas solo con eventos de train (`pos < train_end`). Cuenta todas las
  re-escuchas hasta el final de train, no solo las anteriores al siguiente descubrimiento; F6.3 puede acotarlo.
- Con los 10.000 usuarios de entrenamiento: 3,49M transiciones, 10.000 terminales; 52 % de los descubrimientos
  se re-escucha al menos una vez. Armar un batch cuesta ~2× el de `TrainLoader` (15 ms contra 8 ms con batch 512).

### 2026-11-03

**Evaluación completa de SASRec (F5.4)**

- `src/report/sasrec_eval.py` evalúa el checkpoint de F5.3 con los 115.779 usuarios en `val` y `test`
  (ADR-007) y lo compara con Random, MostPopular e ItemKNN. Resultado oficial (test): nDCG@10 0,1946,
  Recall@10 0,0943, %ΔMedian +8,6 %, frente a ItemKNN 0,0795 / 0,0506 / +46,5 %. En val: 0,2030 con todos los
  usuarios (0,2049 con la muestra de 5.000 de F5.3). El checkpoint recargado reproduce exactamente las métricas
  guardadas. El test se evaluó una sola vez, con la configuración cerrada en F5.3.
- Carpetas: `runs/temporal/test/SASRec/` (como los baselines) y `runs/temporal/val/SASRec_eval/`; en val
  `SASRec/` es la carpeta del checkpoint versionado y no se toca.
- **Pendiente:** la brecha con ItemKNN (0,195 contra 0,080 en test) no se analizó por tramo de historial;
  conviene hacerlo antes de citarla. `stratified.py` ahora incluye SASRec si existe su evaluación de test, pero
  `reports/stratified.md` no se regeneró porque falta la salida de H1 en esta máquina (`make all`).
- `src/report/sasrec_curves.py` genera `fig10` (pérdida por paso) y `fig11` (nDCG@10 de val por época) desde
  `history.json`. La pérdida baja en escalón al empezar cada época (posible memorización de los 10.000
  usuarios de entrenamiento; no probado con más usuarios).

**Pesos del SASRec versionados**

- `.gitignore` deja pasar `data/processed/runs/temporal/val/SASRec/{model.pt,config.json,history.json}` (15 MB):
  el checkpoint del SASRec final de F5.3, para que F5.4 y SQN partan de los mismos pesos sin reentrenar (97 min).
  El resto de `data/processed/` (incluidas las otras corridas de la búsqueda y las listas Top-K) sigue sin
  versionarse. Si el modelo se reentrena, el checkpoint cambia y hay que subirlo de nuevo en el PR que lo cambie.

**Entrenamiento de SASRec (F5.3)**

- Pérdida: cross-entropy sobre los 56.512 ítems con lo escuchado oculto (`next_item_loss`). Bucle en
  `src/models/sequential/train.py`, invocado por `SASRecRecommender.fit`; SQN (F6.3) lo reutiliza pasando otro
  `step_loss`. Optimizador Adam (lr fijo, sin weight decay), máximo 10 épocas, validación cada época con
  nDCG@10 sobre 5.000 usuarios fijos de val, parada tras 3 validaciones sin mejora, se restaura el mejor modelo.
- Búsqueda de un factor a la vez con 1.000 usuarios (`reports/sasrec_hparams.md`): todas las configuraciones
  quedan entre 0,148 y 0,155 de nDCG@10, dentro del ruido de la muestra de val (~2 %); ninguna mejora de forma
  clara a la base. Se elige batch 512 (0,1550); **W = 50 definitiva** (W=100: −0,2 %, W=200: −1,8 % y 3,5× más caro).
- Modelo final con 10.000 usuarios (mejor época 8, 97 min en MPS): val nDCG@10 0,2049 y Recall@10 0,1031, frente a
  0,0902 / 0,0571 de ItemKNN y 0,0213 / 0,0070 de MostPopular sobre los mismos usuarios.
- Los tiempos de la tabla de búsqueda no son comparables entre filas: variaron 4–21 min para configuraciones de
  costo similar (causa no investigada).

### 2026-11-02

**SASRec y dataloader (F5.1, F5.2 parcial)**

- `src/models/sequential/`: la red (`SASRec`), el adaptador a `Recommender` (`SASRecRecommender`) y la capa
  de datos (`SequenceStore`, `TrainLoader`). Ver `docs/data_layer.md` §6 para las reglas que implementa.
- El store guarda cada trayectoria solo hasta `val_end`: no contiene eventos de test por construcción.
- El adaptador aún no entrena (F5.3): sin `checkpoint` emite un warning y deja pesos aleatorios.
- **F5.2 cerrada.** `config/data.yaml` ahora tiene `sequential:` (W provisoria = 50, 10.000 usuarios de
  entrenamiento, batch 256). Costo medido en CPU con pesos aleatorios (`reports/sasrec_cost.md`): paso de
  79 ms (W=50) y 356 ms (W=200); época de 0,3 h y 1,3 h con 10k usuarios.
- **Candidatos: no se usan, medido.** El softmax sobre los 56.512 ítems cabe en memoria (pico < 2 GB) y la salida
  es 26 % (W=50) y 6 % (W=200) del paso; muestrear 1.000 negativos casi no cambia el tiempo. Vale para el
  baseline y para SQN. Los tiempos son de CPU: en GPU hay que volver a correr el script (en MPS, 2,3× más
  rápido, la regla de la muestra habría elegido 20k).
- `.venv/bin/pip` apunta a Python 3.12 pero `.venv/bin/python` es 3.14; instala con
  `.venv/bin/python -m pip`.

### 2026-11-01

**Organización**

- El plan maestro (`docs/project_plan_master.docx`, fases F0–F17) quedó versionado en
  `planning/project_plan.yaml` y espejado en 74 issues con sub-issues y dependencias reales, cuatro
  milestones de entregas y el [Project #5](https://github.com/users/eayaach/projects/5). Ver PR #75.
- Regla de **doble registro** para personas y agentes: todo cambio de estado se marca en la issue/Project y en
  el YAML, con `planning/plan.py`. El workflow `plan-check` la verifica en cada PR. Ver `AGENTS.md` y PR #76.
- Se sacó del repo una copia accidental de metadatos git (`.git (1)/`) y se ignoró en `.gitignore`. Ver PR #76.

**Plan**

- **Curso:** el plan decía IIC3675; el proyecto es de **IIC3633 Sistemas Recomendadores**. Se corrigió el
  plan.
- **Meta del Midterm (6 nov):** llegar con **SQN base** (F6) entrenado y comparado con el baseline
  secuencial. F6 entró al milestone H2. Validación de Q, estudio de rewards y variantes (F7 en adelante)
  quedan para el póster.
- **Dependencias:** en GitHub se modelan solo los bloqueos técnicos por tarea, no las dependencias entre fases
  completas del plan maestro. Por eso EDA, métricas nuevas, la persistencia del Top-K y el análisis
  estratificado pueden avanzar ya.
- **F0.3 ya no espera a F0.1:** el mapeo de trabajos que citan a Lesota et al. no cambia qué encoder usar.
  F0.3 depende solo de la comparación de F0.2.
- **F13.1 nueva:** análisis estratificado por largo de historial sobre los baselines, para corregir la
  lectura de RQ2b en el Midterm. Las diferencias niche/mainstream de H1 se explican en buena parte por el
  largo del historial.

**Metodología**

- **ADR-005:** se descarta al usuario con timestamps de 1970 y los empates se ordenan por orden de aparición en
  el archivo. F1.2 cerrada; F1.1 (secuencias) queda lista para empezar.
- **F0.2:** comparación GRU4Rec vs SASRec terminada.
- **ADR-001: el equipo eligió SASRec** como encoder del baseline secuencial y de SQN. F0.3 cerrada; F5.1 (el
  encoder) queda lista para empezar. Esquema de entrenamiento, pérdida, ventana y muestra se fijan en F5.2–F5.3.
- **ADR-002: re-escuchas como contexto y como recompensa, pero objetivo y evaluación solo de descubrimiento.**
  Las métricas de H1 y las de F4 se calculan igual. F1.1 debe guardar todos los eventos con la marca
  `is_first_listen`. Las re-escuchas para la recompensa se cuentan solo dentro de la ventana de train.
  Se agregó lo que exige a F1.1, F6.1, F6.2, F6.3 y F8.5.
- **ADR-003: trayectorias continuas por usuario, sin cortes de sesión.** Con un corte de 30 minutos, la
  mediana de escuchas por sesión es 2 y el 71% de las sesiones no tiene descubrimientos: SQN se quedaría sin
  transiciones. Evidencia en `reports/sessions.md`. F1.4 cerrada; F5.2 (ventana de contexto) queda lista.

**Implementación**

- **F1.1 secuencias temporales:** `src/data/temporal.py` (`make sequences`, ~6 min) genera
  `data/processed/sequences/` con 252.979.923 eventos de 119.139 usuarios, ordenados cronológicamente y con
  `is_first_listen`. Coinciden con el archivo de counts: una primera escucha por par (50.015.363) y, en una
  muestra de 300 usuarios, las escuchas por par son exactamente el `play_count`. Para leerlas:
  `from src.data.temporal import load_sequences`.
  Dos construcciones dan el mismo contenido: `content_md5` = `ed1710192c25665e201b66fea306a614` en
  `data/processed/sequences/info.json`. Si tu construcción da otro hash, avisa.
- **F1.5 split temporal (ADR-006):** `src/data/temporal_split.py` (`make temporal-split`, ~20 s) reparte los
  descubrimientos de cada usuario 80/10/10 en orden cronológico. 115.779 usuarios elegibles; train 39.992.803
  pares, val 5.007.170 y test 5.007.170 descubrimientos. Train guarda pares con `play_count` dentro de su
  ventana, mismo esquema que H1. Limitación anotada: el corte es por usuario, no por fecha global.
- **F1.6 popularidad y perfiles con el train temporal:** mismas definiciones que H1 (`popularity_from_train`,
  `build_user_profiles`), ahora en `splits/temporal/`. Gini 0,684 y top 10% = 52,1% de las escuchas (H1: 0,653 y
  50,1%); 5.178 ítems head, 10.707 middle, 40.529 tail y 98 sin escuchas en train; 38.593 usuarios por tercil.
  **Con esto la fase F1 queda completa:** cualquier modelo puede entrenar y validarse sin usar información
  futura ni test.
- **Corrección:** son 98 (no 96) los ítems sin escuchas en train; 96 de ellos aparecen en test. Corregido en
  ADR-006 y F8.7.
- **ADR-007, protocolo de evaluación:** parámetros, popularidad y perfiles solo con train; la entrada de cada
  usuario es todo lo escuchado antes del corte (train en `val`, train + val en `test`); relevantes = descubrimientos
  del tramo. Resuelve la pregunta abierta de la guía. Obligatorio para F5.4 y F6.3.
- **F3.1–F3.3 baselines bajo el split temporal** (`reports/baselines_temporal.md`, ~10 min):

  | Modelo (corte test) | nDCG@10 | %ΔMedian | H1: nDCG@10 / %ΔMedian |
  |---|---|---|---|
  | Random | 0,0009 | −84,6% | 0,0016 / −81,4% |
  | MostPopular | 0,0206 | +1.322% | 0,0481 / +1.476% |
  | ItemKNN (k=100) | 0,0795 | +46,5% | 0,4723 / +63,8% |
  | ItemKNN (k=50) | 0,0775 | +32,4% | 0,4826 / +48,2% |

  El orden de H1 se mantiene (ItemKNN domina a MostPopular en calidad y sesgo), pero el nDCG de ItemKNN cae de
  0,47 a 0,08: el split aleatorio de H1 inflaba la calidad, como advertía su informe. Nuevo: k=50 ya no gana
  en calidad (0,0775 vs 0,0795) aunque sesga menos, así que aparece un compromiso calidad–sesgo que en H1 no se
  veía. Listas Top-K guardadas en `data/processed/runs/temporal/` para las métricas de F4.
- **F13.1 análisis por largo de historial** (`reports/stratified.md`): en el split temporal, ItemKNN tiene una
  brecha de nDCG entre grupos de 0,016 sin controlar y de hasta 0,022 dentro de un mismo quintil; el orden de
  %ΔMedian mainstream > middle > niche se da en 3 de 5 quintiles (4 de 5 en H1). La lectura de RQ2b debe
  hacerse por quintil y sin interpretar MostPopular por grupo.
- **F2.3 y F2.4:** `fig6_mainstreaminess` y `fig7_cobertura_temporal` (`src/report/eda_temporal.py`). Queda
  F2.5: ponerlas en el informe del Midterm.
- **Guía de la capa de datos:** `docs/data_layer.md` explica a los tracks B y C qué datos usar, cómo armar los
  ejemplos de SASRec y las transiciones de SQN, y qué no hacer. Deja planteado el protocolo de test pendiente
  (antes de F3.3 y F5.4).
- **Nueva hipótesis F8.7 (#85, Diego): recompensa por escasez de datos del ítem.** Sale del análisis de
  cold-start del split: los descubrimientos de ítems con pocos usuarios en train (la cola larga) son donde el
  modelo sabe menos. Como el soporte en train es casi la misma señal que la popularidad (Spearman 0,973), lo
  distinto es la forma: un bonus absoluto tipo `β / √usuarios`, no relativo al perfil. Se compara con las demás
  recompensas en F8.6; no entra en los resultados del Midterm, sí en la revisión del plan del informe.
- **Reparto:** Elias toma el track A completo, para que la capa de datos (split temporal, popularidad, loaders,
  Top-K persistido) quede lista antes de que B y C la usen. El track C tenía poca carga para el Midterm: en vez
  de mover tareas de otros tracks, se le suma **F4.4** (intervalos de confianza y test pareado por usuario,
  adelantado desde F15) y se adelanta el módulo de recompensas: **F8.1 ya no espera a la Q-head (F6.2)**, solo
  a F1.6, porque las recompensas son funciones puras de la popularidad y el perfil en train.
- **Tracks asignados:** A → Elias, B (SASRec + SQN) → Carlos, C (métricas + RL, incluidas las recompensas
  adelantadas F8.1–F8.5) → Diego. Issues asignadas en GitHub y `owner` en el YAML.
- **Plan maestro (`docs/project_plan_master.docx`) actualizado:** F0 y F1 pasan a EN CURSO, con recuadros de
  avance; aclaraciones de ADR-002 en la Fase 1 y sus ajustes en la Fase 6 (SQN base); nueva lista "Avance
  posterior a H1" en la sección 4; baseline DL y regla de re-escuchas marcados como fijados en la sección 5.
  El `.docx` se actualiza en hitos; el estado del día a día vive en el YAML y en GitHub.
- **Hallazgo (D8):** el archivo de eventos no viene agrupado por usuario, como suponía
  `reports/rl_feasibility.md`; los usuarios aparecen intercalados. Los empates reales son 404.713 (0,16%), no
  95.915. No cambia ninguna decisión: el desempate por posición en el archivo sigue siendo determinista.

**Cómo empezar a trabajar**

Setup, una vez por persona:

```bash
git pull
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
make sequences                              # baja el dataset (2,6 GB) si falta, tablas globales y secuencias (F1.1)
make test                                   # la primera vez construye también el split de H1
gh auth refresh -h github.com -s project    # permiso para que plan.py toque el Project
.venv/bin/python planning/plan.py check     # tiene que terminar con "0 errores"
```

`data/` no se versiona: cada uno construye sus datos con esos comandos. No hace falta `make all`, que vuelve a
correr todo H1 (ItemKNN incluido) y regenera los reportes. Al terminar, `content_md5` en
`data/processed/sequences/info.json` debe ser `ed1710192c25665e201b66fea306a614`.

Flujo por tarea (detalle en [`planning/README.md`](../../planning/README.md)):

1. Asignarse la issue `[Fx.y]` y correr `python planning/plan.py status Fx.y in_progress`.
2. Branch con el nombre que sugiere la issue. Nada directo a `main`.
3. Al terminar: `plan.py status Fx.y done`, `plan.py unblocked --apply` y `plan.py check`. El cambio del
   YAML va en el mismo PR, con `Closes #N`.
4. Si usan un agente (Claude Code, Codex, Cursor), lee `AGENTS.md` solo y sigue la misma regla.

Reparto por track (actualizado el 2026-11-01, después de F1.1):

| Track | Responsable | Carga pendiente hasta el Midterm | Qué toma |
|---|---|---|---|
| A — Data + Evaluation | **Elias** (`eayaach`) | 23 puntos | F1.4 sesiones, F1.5 split temporal, F1.6, F3.1, F3.2, F3.3, F2.3–F2.5, F13.1. Deja la capa de datos lista para que B y C solo la consuman. |
| B — Sequential + SQN | **Carlos** (`carlosiskindacool`) | 29 puntos | **F5.1 encoder SASRec** (ruta crítica), F5.2–F5.4, F6.1, F6.2, F6.3 |
| C — Métricas + RL | **Diego** (`dgolzm`) | 13 puntos + 13 adelantables | F4.1, F4.2, F4.3, **F4.4 intervalos de confianza** (nueva), F0.1, F6.4; y, apenas esté F1.6, el módulo de recompensas F8.1–F8.5 |

F5.1, F1.5 y F1.4 → F5.2 son tres ramas del mismo largo que convergen en F5.3 (entrenamiento): conviene
avanzarlas en paralelo.

Track C tiene poca carga para el Midterm: quien lo tome debería apoyar a B, que es el que define si SQN base
llega a tiempo.


### 2026-11-23

Reenfoque solicitado por Elias tras feedback RL/RSYS, documentado en [ADR-010](ADR-010-reenfoque-cierre.md).
Se conserva literalmente RQ3 de la propuesta: «¿Puede una variante de SQN con una recompensa sensible
al sesgo reducirlo manteniendo calidad competitiva?». Grupos de usuario e historial guían las conclusiones.

Acuerdo final de métricas: mediana de |delta_u|, dirección/distribución de delta_u, nDCG/Recall@10 y calidad
por regiones de ítems, globalmente y por grupos/quintiles. ARP, APLT, Coverage y Gini quedan fuera de la
suite final, conservando la evidencia histórica. Se fija tolerancia de caída relativa de nDCG <= 5%
frente a SASRec globalmente y en cada grupo, con selección en validation. No se incorporan JSD ni IPS.

Elias eligió explícitamente re-ranking por desviación de mediana respecto al historial individual.
Se retira el objetivo de composición y la enumeración de 66 composiciones; #122 verifica un optimizador
de mediana en candidatos acotados y #123 mide su frontera. Se conserva el orden útil sugerido por RL:
evaluación/baseline, control de lista sin reentrenar, recompensas/controles y análisis.

SAC de Xin sigue aprobado como variante acotada (#124 implementación, #125 piloto). Si pasa a ser central,
se compara horizonte dentro de SAC y se incluyen sus semillas. Se reconcilia F2.5 y se cierran tareas
históricas de H2 sin modificar PR #113. Registro local pendiente de PR; F4.6/F12.1 aún no implementados.

Se crea `docs/hilo_logico_investigacion.md` como documento vivo del argumento, hipótesis y evidencia.
Elias solicita que `AGENTS.md` indique actualizarlo con los hallazgos importantes durante las iteraciones.
Los resultados se enlazan a reportes reproducibles; las decisiones y estados conservan sus registros propios.

Reparto operativo ajustado a petición de Elias: implementa arquitecturas/componentes y distribuye
entrenamientos entre Carlos y Diego. Se asignan las tareas abiertas y se separan implementación/
ejecución: F5.6 (#126) entrena el baseline de F5.5 y F10.10 (#127) implementa el control
que entrena F10.7. Dependencias y responsables se reflejan en GitHub, Project y YAML.
Se aclara que F4.6 se verifica con modelos/listas disponibles; la comparación de todos los modelos
futuros corresponde a F13.2/F16. F4.5 tiene su contenido documentado y queda pendiente de incorporación/
revisión por PR. El hilo lógico registra la descomposición y el acuerdo metodológico no cambia.

F4.6 (#117) implementada por instrucción de Elias: suite final temporal, persistencia, calidad por regiones,
bootstrap y reporte extensible desde listas guardadas. Se verificaron las métricas previas sin cambios
numéricos y se generó `reports/final_metrics_val.md`; el hallazgo sobre mayor magnitud de desajuste del
SQN de referencia está registrado en el hilo lógico con su evidencia. Pruebas completas: 185 passed;
comprobación focalizada posterior: 36 passed. F4.5 y F4.6 pasan a done en YAML/Project con evidencia;
las issues se cierran formalmente al integrar el PR. Cambios locales aún sin commit ni publicación.

Publicación autorizada por Elias: rama `f0/replan-final-feedback` y [PR #128](https://github.com/carlosiskindacool/rsys-g10-proyecto/pull/128).
Implementación y plan subidos para revisión; el merge y el cierre formal de #116/#117 siguen pendientes.

### 2026-11-24

Se implementaron #118, #119 y #122 en paralelo. Evidencia: ADR-011, docs/handoff_carlos.md y reportes generados. Suite completa: 210 passed; verificación focalizada posterior al ajuste numérico del re-ranking: 26 passed.

La auditoría requiere una referencia adicional de razón cinco: #129 (F6.6), Carlos. Escala C elegida por el proyecto; no atribuida como valor absoluto del paper. Se restauran correctamente parámetros de referencia al recargar SQN; los pesos históricos B no cambian. GRU-CE y el optimizador tienen smokes reales, no corridas completas.


Ajuste explícito de Elias (2026-11-24): se descarta C/#129 como not planned, sin corrida completa; se mantiene B como adaptación elegida de la misma señal y se retira el bloqueo de F16. Se preparan handoff/carlos.md y handoff/diego.md, que exigen revisar issues y pedir al agente un resumen de estado e hilo lógico. SAC/#124 pasa a in_progress para investigación previa a implementación.

Publicación: [PR #130](https://github.com/carlosiskindacool/rsys-g10-proyecto/pull/130), sobre #128, con handoffs por persona e implementaciones. Suite final: 211 passed; plan check: 0 errores.

Investigación SAC de #124: [paper, código oficial y propuesta de integración](../research/sac_xin_investigacion.md). La descarga pública selectiva permitió inspeccionar seis scripts oficiales; reemplaza la limitación previa de acceso registrada en #119. Se confirma TD + CE ponderada por Q detenido; se documentan diferencias de escala TD, T y optimización. Se preserva B y el descarte de C. El plan de implementación añade verificaciones de signo/escala y de checkpoint posterior a warm-up. No se ha implementado ni entrenado SAC; #124 continúa in_progress.

Implementación SAC de #124: [ADR-012](ADR-012-sac-xin.md), [guía](../sac_xin.md) y reportes de dry run
corto/mayor. Suite completa: 235 passed; MPS y CPU verificados, incluyendo gradientes y recarga.
SQN conserva pérdidas/comportamiento por defecto y sus artefactos intactos. Se añaden contadores de
actualizaciones completadas, selección posterior a warm-up y salida incompleta explícita cuando no
se alcanza esa fase. No hay normalización/recorte oculto de Q ni resume exacto de entrenamiento.

Los dry runs muestran Q negativos y calidad no monótona; son verificaciones funcionales con presupuestos
distintos, no una ablación causal de warm-up ni una comparación final. Se mantiene #125 para experimentos
y #49/#50/#56/#57 para señal/escala; #127 sigue pendiente. Los hallazgos están en el hilo lógico.

Cierre administrativo de #118/#119/#122: su código y evidencia ya están integrados en main mediante #130 y #128. Al haberse integrado #130 primero sobre una rama intermedia, las issues no se cerraron automáticamente; se cierran como completed, con YAML done ya presente en main.

Prepiloto B autorizado por Elias, con Carlos como owner de #125 y Elias colaborador. Diseño fijado en ADR-013/config/sac_b_pilot.yaml antes de resultados: dos warm-ups y un control SQN pequeño, mismo presupuesto, inicialización y ventana de selección. Fuente: [reporte generado](../../reports/sac_b_pilot.md). Suite completa: 237 passed.

Ambas variantes SAC mejoran las estimaciones de calidad frente al control acotado; T384 es el mejor punto observado. Los snapshots de MPS muestran pequeñas diferencias numéricas previas a la transición, pese a inicialización idéntica. Los intervalos por usuario no cubren esa variación ni las semillas. Se conserva SQN-B completo sin reentrenarlo y sus hashes no cambian. No es una demostración de mitigación ni de calidad competitiva frente a la referencia de mayor presupuesto.

Se prepara config/sac_b_candidate.yaml para una corrida más larga con B: arquitectura, muestras y máximo presupuesto iguales al SQN-B existente. Fue validada su construcción y hashes de muestras; en esa etapa aún no se había ejecutado el presupuesto completo (resultado posterior abajo). #125 permanece in_progress y conserva sus dependencias para la comparación anti-sesgo, re-ranking y control ponderado.

Entrenamiento completo SAC-B T384 autorizado por Elias: misma arquitectura, B/gamma0.5, seed42, 10000 usuarios train y 5000 val, hasta20 épocas/paciencia6 como SQN-B. Se usa telemetría observacional después de las actualizaciones completadas; las pruebas verifican que no cambia los pesos respecto a SAC estándar. El modelo SQN-B existente se conserva para la comparación posterior en validation. No se cambia test ni la señal de reward durante la corrida.

**Resultado del entrenamiento completo SAC-B T384**

Se completó el entrenamiento autorizado y la [comparación generada](../../reports/sac_b_full_comparison.md) con SQN-B y SASRec en los mismos usuarios de validation. [Registro/reproducción](../sac_b_full_training.md). SAC-B tiene menor nDCG y mayor desajuste que SQN-B; los IC globales por usuarios excluyen cero para esas diferencias, pero no sustituyen réplicas. El efecto de desajuste es más claro en niche/mainstream; middle incluye cero. Cumple el criterio de calidad frente a SASRec, lo cual no demuestra mitigación.

La ventaja del prepiloto no se trasladó a esta corrida de presupuesto completo. Q/pérdidas permanecen finitos; la calidad no es monótona y se conserva el mejor checkpoint. SQN-B original conserva hashes y la reevaluación de los tres checkpoints reproduce sus métricas de selección. Suite completa: 245 passed; plan sin errores. Hallazgo incorporado al hilo lógico y handoffs. No se cambia método/recompensa ni se promueve SAC a central con esta evidencia de una semilla y B; #125 continúa parcial por sus dependencias anti-sesgo, control y re-ranking.

**Límite al extrapolar la calibración T384**

Al interpretar SAC-B se registró en el [hilo lógico](../hilo_logico_investigacion.md) que el mismo T absoluto ocupaba tres épocas del piloto y aproximadamente 0,056 épocas del entrenamiento completo. Esto limita la validación del warm-up para el nuevo presupuesto; no demuestra que fuera insuficiente ni selecciona otro T. El CSV regional muestra mejor nDCG head y peor middle/tail, sin identificar la causa. Se conserva SQN como método central y la comparación con recompensa de mitigación de #125 permanece pendiente; esta nota no cambia el plan ni autoriza otra corrida.

**ADR-014: dos candidatas de mitigación y control supervisado inmediato**

Por solicitud de Elias, Diego debe definir/implementar dos penalizaciones distintas respecto al historial y ejecutar un piloto de cinco configuraciones: B y dos intensidades por candidata. [Decisión](ADR-014-dos-candidatas-recompensa.md). #56/#57 fijan escalas y alphas antes de comparar rendimiento; #64 selecciona una para gamma, SAC, control ponderado y réplicas. No se cambia la suite ni se reabren A-E/C/composición. [Control supervisado](../control_supervisado_ponderado.md): SASRec con CE ponderada por recompensa inmediata transformada y normalizada, sin Q/TD/bootstrap; Elias implementa #127 y Diego entrena #121. Fórmulas y código siguen pendientes: se ajustan alcance/DoD en YAML, issues y handoffs, conservando responsables, estados y dependencias.

## 2026-11-25

**Exploración preliminar autorizada de recompensas (#50)**

Elias añade [dos propuestas documentadas y fuentes primarias](../research/recompensas_preliminar.md), con [diagnóstico train-only generado](../../reports/reward_candidates_exploration.md), configuración, CSV y figura. Se mantienen B y el historial individual, sin cambiar capa de datos o modelos. Igual alpha penaliza más con la desviación recortada que con la distancia simétrica; se proponen intensidades comparables por atenuación media, todavía no fijadas para el piloto. Se conserva el contraejemplo de listas con mediana correcta y costo individual positivo. No hay entrenamiento ni selección con validation/test. Diego sigue owner, Elias colaborador; F8.2/Project pasan a in_progress como avance parcial. No hay nueva decisión metodológica definitiva ni cierre de #50.

## 2026-11-26

[ADR-015](ADR-015-recompensa-por-cancion.md) integra las dos recompensas por canción de #49/#50 y justifica su relación con el feedback del profesor. [Evidencia funcional](../../reports/profile_reward_smoke.json).

**F9.1/F9.2 · Intensidades congeladas para el piloto.** Adoptamos reducción relativa media por transición de B del 5% y del 15%, calibrada sobre las seis épocas planificadas. Conservamos la escala original de cada costo y los mismos α en los controles posteriores. [Configuraciones, presupuesto, diagnóstico y comandos](../../reports/f54_calibration/README.md).

**#54 · Piloto SQN finalizado.** [Reporte, cinco checkpoints identificados, calidad y desajuste por grupo](../../reports/reward_study.md). Todas las recompensas mejoran el desajuste respecto al control pareado. Ninguna queda admisible por ADR-010 frente al SASRec de referencia. #64 recibe el resultado negativo para el criterio conjunto.

### 2026-11-27 · Seguimiento de #54 a presupuesto completo

Elias autorizó una corrida adicional de la recortada fuerte con el mismo presupuesto de SQN-B. La recompensa y α se conservaron desde la calibración. Se satisface el umbral de calidad, pero aumenta el desajuste frente al control en cada grupo, también al reevaluar los 1.000 usuarios del piloto en conjunto. Se entrega la evidencia a #64. El resultado corresponde a la semilla 42 y a validación temporal. [Reporte reproducible](../../reports/f54_full/README.md) y [protocolo](../../reports/f54_full/protocol.md).

### 2026-11-26

Frontera del re-ranking por mediana (F12.2, #123), ejecutada por Carlos en validation sobre la cohorte
completa con los checkpoints SASRec y SQN-B existentes (hashes verificados frente a los usados en la
comparación SAC-B). Grilla λ ∈ {0, 0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.3, 1}, fijada antes de los
resultados en `config/rerank_frontier.yaml` y calibrada solo con cantidades del pool que no usan relevantes:
0,3 y 1 cierran la grilla en la saturación del optimizador. Referencia de calidad: `SASRec_eval`, las listas
originales; la base del pool coincide con ella salvo en el conjunto Top-10 de un usuario (desempate).
`src.rerank.run` acepta `lambdas` (modo frontera) sin cambiar el smoke; `src.report.reranking_frontier` aplica
la regla de ADR-010 y genera [reports/reranking.md](../../reports/reranking.md). Elegidos: λ=0.05 (SASRec) y
λ=0.1 (SQN), ambos dentro de la tolerancia global y por grupo. Interpretación y alcance en el hilo lógico.

### 2026-11-27 · Traspaso de responsabilidades y cierres

A petición de Elías, Diego asume sus asignaciones abiertas. Coordina #47, #127 y #72, y comparte #125, #70, #72 y #74 con Carlos según el plan. Las issues #49, #50, #54, #56 y #57 se cerraron con evidencia de los PR de recompensas. Las fases de métricas (#29), SQN-B (#38), recompensas (#48), escala (#55) y frontera (#65) cumplieron sus criterios de salida. #123 ya se había cerrado al integrar la frontera de Carlos. La selección experimental #64 sigue a cargo de Carlos. [Documentos de traspaso](../../handoff/README.md).

### 2026-11-27 · Baseline GRU-CE (F5.6)

F5.6 (#126): GRU-CE entrenado en MPS (10 épocas, 68.110 actualizaciones, 1 h 48 min con la evaluación) y
evaluado en los 115.779 usuarios de validation. La mejor época fue la última (9), así que el modelo no
convergió dentro del presupuesto común; no se extendió para no romper la comparabilidad con SASRec.
En la suite final, nDCG@10 es 0,1789 frente a 0,2030 de SASRec y la mediana |δ_u| es 62,7 % frente a
54,8 %; no cumple la tolerancia de 5 %. Registro completo en docs/gru_ce_baseline.md y hallazgo en el
hilo lógico. `src/report/final_metrics.py` ahora escribe la ruta de artefactos relativa al repo, para que
el reporte versionado no dependa de la máquina.

### 2026-11-28 · #64: la simétrica al 15% a presupuesto completo

Carlos entrenó la simétrica (α = 0,53118) en la misma versión y con el mismo presupuesto que la recortada y SQN-B
(MacBook Air M4, MPS, 6 h 07 min; early stop tras 19 épocas). En validation conserva la calidad frente a SASRec,
pero la mediana de |Δ_u| sube 3,07 puntos frente a SQN-B (IC [2,78, 3,40]), con desplazamiento hacia lo popular y
el mayor aumento en niche. Ninguna de las dos candidatas cumple el objetivo conjunto. `src/report/sqn_full_reward.py`
ahora acepta `--case/--run-dir/--out/--eval-dir`; sin argumentos reproduce el reporte de la recortada.
[Reporte](../../reports/f64_full/README.md). Pendiente: acordar con Diego la configuración de los controles; la
recomendación de Carlos es usar una penalización (opción B del hilo lógico), no B.

**Cierre de #64.** [ADR-016](ADR-016-configuracion-sqn-bias-controles.md): Carlos fija la recortada al 15 %
(α = 0,328683) como configuración de los controles #120, #121 y #125. Es la candidata que menos aumentó el
desajuste frente a SQN-B y la de mayor nDCG; ninguna lo redujo, así que no se presenta como mitigación lograda.
El ADR registra recompensa, escala, γ, presupuesto, semilla, datos, versión, criterio de checkpoint y el uso
previo de test.

### 2026-11-28 · Una semilla en la entrega final

Por decisión de Elías se difieren las réplicas de entrenamiento de F15 (#70). La semilla 42 y los checkpoints ya elegidos se conservan para los controles. F16 (#71) reporta intervalos pareados por usuario y el costo de cada corrida. Las conclusiones quedan condicionadas a los entrenamientos observados. Este ajuste actualiza el alcance de réplicas de ADR-010 y ADR-016.

### 2026-11-28 · Evaluación del control supervisado ponderado

La #121 completó el presupuesto de SASRec con la recortada de ADR-016. El control mejoró el desajuste respecto al historial en niche, middle y mainstream, con nDCG dentro de la tolerancia de ADR-010. Se utilizaron la semilla 42 y la cohorte completa de validación. [Reporte reproducible](../../reports/f121/README.md).

### 2026-11-29 · SAC frente a SQN con la recortada (#125)

SAC de Xin entrenado con la recortada de ADR-016, con los datos, la muestra, γ y el presupuesto de SQN-Bias, cumple la tolerancia de calidad y baja el desajuste frente a SQN-B, pero no se separa de SASRec y queda sobre el control ponderado de #121. No pasa a la comparación central, no se abre un barrido adicional y no corresponde la ablación de γ dentro de SAC. La regla de decisión se escribió después de ver las cifras de validación y queda como propuesta para el equipo. [Reporte reproducible](../../reports/sac_comparison.md).


### 2026-11-29 · Avance de #120 y artefactos para el contraste directo

Se incorpora el reporte de Carlos sobre γ = 0 y se comparten las listas completas de validación y el checkpoint de la recortada con γ = 0,5. El paquete permite calcular la diferencia pareada y aplicar el mismo reordenamiento a ambos brazos. #120 sigue en curso. [Reporte](../../reports/f120/README.md) · [Descarga verificada](https://github.com/carlosiskindacool/rsys-g10-proyecto/releases/tag/f120-gamma05-seed42).

### 2026-11-29 · Cierre de #120 (F10.6)

Con los artefactos de Elías, Carlos completó el contraste pareado γ = 0 − γ = 0,5 en validación. Sin re-ranking, γ = 0
tiene 1,81 pp menos de desajuste (IC [−2,10, −1,50], los tres grupos excluyen cero) y 0,0010 menos de nDCG. Con el
mismo re-ranking de F12.2 (λ = 0,1 en ambos) el desajuste se iguala (−0,007 pp, IC [−0,037, 0,021]). Con la recortada,
el bootstrap no aporta a la mitigación. Es una semilla por brazo, en máquinas distintas, y se informa como
observación offline. `src/report/f120_gamma.py` agrega la comparación tras el re-ranking; la frontera usa
[reports/f120/rerank.yaml](../../reports/f120/rerank.yaml), que es la grilla de F12.2 sin cambios.
[Reporte](../../reports/f120/README.md) · [Frontera](../../reports/f120/reranking.md).
