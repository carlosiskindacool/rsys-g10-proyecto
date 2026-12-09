# Hilo lógico de la investigación

Documento vivo para contrastar el argumento del proyecto con la evidencia que vayamos obteniendo.
Última actualización: 2026-11-25. Registro inicial solicitado por Elias; publicado para revisión en [PR #128](https://github.com/carlosiskindacool/rsys-g10-proyecto/pull/128).
Trabajo relacionado: [F4.5 #116](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/116),
[F16 #71](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/71) y
[F17 #72](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/72).

Las decisiones metodológicas vigentes están en [ADR-010](decisions/ADR-010-reenfoque-cierre.md).
El estado de tareas y las dependencias están en [el plan](../planning/project_plan.yaml) y GitHub.
Las cifras, tablas y figuras se producen desde el código y viven en sus reportes o artefactos.
Este documento conecta esa evidencia con las hipótesis y conclusiones; no reemplaza esas fuentes.

## 1. Pregunta y alcance

> ¿Puede una variante de SQN con una recompensa sensible al sesgo reducirlo manteniendo calidad competitiva?

Es la RQ3 original de [la propuesta](../reports/entrega_1/propuesta.tex). Conservamos también las preguntas
sobre sesgo de los baselines (RQ1), relación calidad–sesgo (RQ2) y diferencias entre usuarios niche,
middle y mainstream (RQ2b). Los grupos de usuario y el control por largo de historial guían las
conclusiones de la mitigación; no sustituyen la pregunta principal.

El método central es SQN con una recompensa sensible al sesgo. Re-ranking, supervisión ponderada,
gamma y SAC de Xin son comparaciones o variantes para interpretar su resultado. Un efecto nulo,
negativo o desigual entre grupos es una respuesta válida.

## 2. Qué significa mitigar el sesgo en este proyecto

La referencia es el historial individual observado. Una canción popular puede ser coherente con un
usuario mainstream y representar un desplazamiento importante para otro de nicho. Buscamos reducir
el desajuste de popularidad respecto a ese historial, conservando calidad observada de recomendación.

- Popularidad P(i): reproducciones totales de train.
- Perfil m_u: mediana de P(i) sobre ítems distintos del historial de train de cada usuario.
- Lista L_u: Top-10 de descubrimientos; excluye lo escuchado antes del corte de evaluación.
- Popularidad, perfiles, regiones de ítems, grupos de usuarios y estratos de historial se fijan con train.
- Selección de recompensas, pesos, checkpoints y lambda: solo validation. El test previamente consultado
  en entregas anteriores se declara; los nuevos resultados de test no ajustan esas decisiones.

    delta_u = 100 * (mediana(P(i): i en L_u) - m_u) / m_u

| Medida acordada | Papel en el argumento |
|---|---|
| Mediana entre usuarios de \|delta_u\|, menor es mejor | Magnitud principal del desajuste individual; el valor absoluto se aplica antes de agregar. |
| Mediana y p25/p75 de delta_u con signo, referencia 0 | Distinguir recomendaciones más o menos populares que el historial y mostrar heterogeneidad. |
| nDCG@10 y Recall@10 medios | Evaluar calidad observada; mayor es mejor. |
| nDCG@10 por región head/middle/tail | Evaluar aciertos regionales conservando las posiciones originales del Top-10. |
| Recall micro@10 por región | Aciertos regionales totales divididos por relevantes regionales totales; reemplaza el nombre hit_rate. |

Todas las medidas se analizan globalmente y por grupo de usuario, controlando además los quintiles de
cantidad de ítems distintos del historial de train. Informar tamaños y elegibilidad. Las regiones de
ítems y los grupos de usuarios son ejes diferentes: un usuario mainstream puede descubrir ítems tail.
Los ítems unseen se mantienen separados de tail. Casos indefinidos y detalles de agregación: ADR-010.

Calidad competitiva se operacionaliza con una caída relativa de nDCG@10 de hasta 5% frente a SASRec
sin mitigación, globalmente y en cada uno de los tres grupos. Es un criterio práctico predefinido,
no una prueba estadística de no inferioridad. La selección se hace en validation; cualquier
incumplimiento en evaluación final se muestra. Entre configuraciones elegibles, se prioriza menor
mediana de la magnitud del desajuste; los desempates se resuelven según ADR-010.

ARP, APLT, Catalog Coverage y Gini de exposición quedan fuera de la suite final, conservando el código
y la evidencia históricos. Tampoco se incorporan JSD ni nDCG ponderado por popularidad/IPS.

## 3. Narrativa y secuencia experimental

### Paso 1 — Diagnosticar el desajuste de los modelos de referencia

Evaluamos Random, MostPopular, ItemKNN, SASRec y un baseline secuencial adicional justificado. La
comparación establece calidad, magnitud y dirección del desajuste, así como sus diferencias entre
grupos e historiales. MostPopular sirve como control descriptivo; una brecha entre grupos definidos
por la propia popularidad del historial no demuestra por sí sola un efecto injusto del algoritmo.

Evidencia esperada: tablas de la suite final y distribuciones por usuario, con cohortes comparables.
Trabajo: F4.6 (#117), implementación F5.5 (#118), entrenamiento F5.6 (#126) y evaluación estratificada F13.2 (#68).

### Paso 2 — Separar el efecto de SQN del efecto de nuestra recompensa

Auditamos SQN sin mitigación: fidelidad al método de Xin, adaptación de click/compra a descubrimiento/
reescucha, estabilidad, canal de influencia de Q y presupuesto. Así tendremos una referencia para
medir el cambio que introduce el término anti-sesgo.

La evidencia histórica muestra una mejora leve de calidad junto a un mayor desplazamiento positivo
en la métrica con signo. Es un antecedente preliminar, no una demostración de robustez ni un resultado
de la nueva suite completa. Fuente: [SQN actual](../reports/sqn_eval.md). La magnitud ya fue recalculada
en validation con la suite final (E1): confirma un mayor desajuste de SQN de referencia frente a SASRec.
La conclusión se limita a la semilla observada; su robustez entre entrenamientos queda como trabajo futuro.

Las curvas de pérdidas y Q respaldan el diagnóstico del entrenamiento. El rendimiento se evalúa con
listas y métricas de validation: la recompensa fija de las transiciones del log no mide por sí sola
el desempeño de una nueva política.

Trabajo: F6.5 (#119), F7.2 (#45) y F7.4 (#47).

### Paso 3 — Medir cuánto corrige una selección directa de la lista

El re-ranking elige diez canciones desde un conjunto mayor de candidatos, equilibrando scores de
relevancia estimada y desviación absoluta de mediana respecto al historial. Cambiar únicamente las
posiciones de las mismas diez canciones no modifica su mediana.

    maximizar suma_{i en S} q_u(i) - lambda * |mediana(P(S)) - m_u| / m_u

Se estudia la frontera calidad–desajuste en validation y se seleccionan puntos con el criterio acordado.
Se aplica el mismo procedimiento sobre SASRec y SQN de referencia; luego se reutiliza para los modelos
nuevos que correspondan. El benchmark responde cuánto se puede mitigar sin reentrenar.

La enumeración de las parejas centrales por popularidad puede optimizar este objetivo aditivo dentro
del pool declarado. Medir costo antes de fijar N; verificar con búsqueda exhaustiva pequeña. Registrar
la transformación de scores, los candidatos y cualquier truncamiento. La enumeración de 66 composiciones
y JSD quedan fuera del enfoque actual. No se promete optimalidad para nDCG ni para todo el catálogo.

Trabajo: F12.1 (#122), F12.2 (#123).

### Paso 4 — Probar la intervención central: SQN-Bias

Definimos dos candidatas por ítem que combinan B con penalizaciones distintas del desajuste de
popularidad respecto al usuario, según [ADR-014](decisions/ADR-014-dos-candidatas-recompensa.md).
Diego justifica ambas fórmulas y su escala; aún no se adopta una distancia o normalización concreta.
El piloto compara B y dos intensidades de cada candidata; después se selecciona una para los controles.

Debe explicar qué se premia, cómo trata recomendaciones por encima y por debajo del perfil y por qué
podría mejorar el desajuste de la lista. Una señal local por canción no garantiza optimizar su mediana.
La hipótesis se prueba comparando SQN de referencia y SQN-Bias con condiciones comparables.

Controlamos escala antes del piloto, comparamos cinco configuraciones en validation y congelamos una
candidata y su peso. Un piloto sin mejora también se registra; no se amplía el barrido hasta obtener un éxito.

Trabajo: F8.1 (#49), F8.2 (#50), F9.1 (#56), F9.2 (#57), F8.6 (#54) y F11 (#64).

### Paso 5 — Explicar el mecanismo con controles acotados

| Comparación | Qué permite investigar | Trabajo |
|---|---|---|
| SQN de referencia vs SQN-Bias | Efecto de incorporar el término anti-sesgo con relevancia base comparable. | F11 #64 |
| SQN-Bias con gamma=0 vs gamma=0.5 | Efecto del bootstrap en el entrenamiento. Ambos modelos conservan contexto secuencial. | F10.6 #120 |
| Supervisión ponderada por recompensa vs SQN-Bias | Si reponderar la pérdida con una señal inmediata alcanza resultados similares sin aprender Q. | Implementación F10.10 #127; entrenamiento F10.7 #121 |
| SQN vs SAC de Xin | Si ponderar la pérdida supervisada con Q aprendido hace más efectiva la señal. | F10.8 #124 / F10.9 #125 |
| Modelos con y sin el mismo re-ranking | Si entrenamiento y selección final se complementan, y qué cambia dentro de los candidatos disponibles. | F12 / F14 #69 |

SAC significa Self-Supervised Actor-Critic de Xin. Compararlo bajo recompensa, gamma, presupuesto y
protocolo de re-ranking comunes. Si se vuelve el método central, evaluar gamma dentro de SAC con semilla 42;
una corrida piloto se declara preliminar. Su descarte documentado por inestabilidad es admisible.

No convertir estas comparaciones en un producto factorial completo: cada una responde una pregunta
acotada. Detalles de formulación: [Xin et al.](https://arxiv.org/pdf/2006.05779).

### Paso 6 — Construir las conclusiones desde los usuarios y su incertidumbre

Analizamos los modelos finales por niche/middle/mainstream y por largo de historial. Buscamos qué
grupos mejoran o empeoran, cuánto pagan en calidad y si la tendencia se conserva dentro de estratos
comparables. La calidad por regiones de ítems permite examinar los descubrimientos relevantes de
head/middle/tail; no reemplaza la referencia histórica individual.

La comparación central se evalúa con la semilla 42. El bootstrap pareado estima incertidumbre entre usuarios con los modelos entrenados fijos. No presentar un intervalo sobre usuarios como robustez entre
entrenamientos. Las comparaciones reordenadas deben declarar los pools; diferencias entre pools
limitan atribuciones sobre selección y entrenamiento.

Trabajo: F13.2 (#68), F14 (#69) y F16 (#71). F17 (#72) y el póster (#74) pueden redactar el
problema, método y estructura mientras se obtienen resultados.

## 4. Hipótesis a contrastar, sin resultados anticipados

| ID | Hipótesis o cuestión experimental | Qué debe mostrar la evidencia |
|---|---|---|
| H1 | La recompensa propuesta reduce el desajuste de SQN preservando calidad competitiva. | Comparación con referencia y SASRec, magnitud y signo, criterio de calidad y grupos en la semilla evaluada. |
| H2 | El ajuste directo de lista ofrece una alternativa o complemento a la mitigación aprendida. | Fronteras con/sin re-ranking y candidatos/costo declarados. |
| H3 | Los efectos varían entre grupos de usuario y no se explican solo por largo de historial. | Comparaciones por grupo y dentro de quintiles, con tamaños e incertidumbre. |
| H4 | El bootstrap aporta a las métricas evaluadas más allá de la señal inmediata. | Gamma=0 vs 0.5 con controles de escala y condiciones comparables; sin inferencia de comportamiento futuro real. |
| H5 | El canal de ponderación por Q aprendido aporta frente a SQN o ponderación inmediata. | SAC vs SQN y control supervisado en condiciones declaradas. |

H4 y H5 explican el mecanismo; no son condiciones para que H1 tenga una respuesta científica válida.

## 5. Registro de evidencia que iremos completando

Las filas pendientes son preguntas abiertas. Una fila se actualiza a partir de un reporte, una corrida
identificable o una verificación reproducible. Indicar qué cambia en el argumento incluso cuando el
resultado sea nulo o contradiga la expectativa.

| ID | Pregunta/resultado | Estado de evidencia | Fuente | Implicación actual |
|---|---|---|---|---|
| E0 | SQN de referencia frente a SASRec en la entrega anterior. | Preliminar; suite anterior y una semilla por modelo principal. | [sqn_eval.md](../reports/sqn_eval.md) | La mejora leve de calidad no vino acompañada de menor desplazamiento positivo; motiva evaluar mitigación explícita. |
| E1 | Baselines con suite final, magnitud individual y cortes por usuario. | Implementado/verificado con los seis modelos disponibles en validation; una semilla por modelo principal. GRU-CE (F5.6) entrenado y evaluado en la cohorte completa: una semilla, mejor época en el límite del presupuesto. | [Reporte generado](../reports/final_metrics_val.md) y sus artefactos/manifest. | SQN de referencia mejora levemente nDCG y aumenta la magnitud del desajuste frente a SASRec; el resultado no era solo una lectura de la mediana con signo. GRU-CE queda por debajo de SASRec en calidad y con más desajuste. |
| E2 | Auditoría del SQN de referencia. | F6.5 verificada; estabilidad F7.2 medida en el [reporte](../reports/stability_summary.md). | [Auditoría generada](../reports/sqn_reference_audit.md) | B se conserva como adaptación razón dos; C descartada por decisión de Elias (#129, not planned); mitigación sobre B fija. |
| E3 | Optimizador y frontera del re-ranking por mediana. | F12.1 verificada; frontera F12.2 completa en validation (cohorte completa, una semilla por modelo base, λ elegido por modelo). | [Frontera](../reports/reranking.md); smokes [SASRec](../reports/rerank_optimizer_smoke_sasrec.md), [SQN](../reports/rerank_optimizer_smoke_sqn.md) | Seleccionar la lista dentro del pool reduce fuertemente la mediana de \|Δ_u\| dentro de la tolerancia de calidad: es la vara contra la que se mide SQN-Bias (H2). No prueba calibración de toda la distribución. |
| E4 | Dos candidatas de recompensa, escala y selección de SQN-Bias en validation. | Piloto y dos corridas completas en validación; candidata de controles fijada en ADR-016. | [Fuentes/propuestas](research/recompensas_preliminar.md), [diagnóstico reproducible](../reports/reward_candidates_exploration.md), [calibración y sondeos](../reports/f54_calibration/README.md) | [Piloto #54](../reports/reward_study.md): las cuatro variantes reducen la magnitud frente a B; ninguna cumple calidad frente a SASRec. En el [seguimiento a presupuesto completo](../reports/f54_full/README.md) la recortada al 15% cumple calidad y aumenta el desajuste en los tres grupos. La [simétrica al 15%](../reports/f64_full/README.md) repite el patrón con un aumento mayor: ninguna candidata cumple el objetivo conjunto. [ADR-016](decisions/ADR-016-configuracion-sqn-bias-controles.md) congela la recortada (la que menos aumentó el desajuste) para los controles; no es una mitigación lograda. |
| E5 | γ = 0 frente a γ = 0,5 con la misma recompensa. | F10.6 completa en validación: contraste pareado entre brazos, sin y con el mismo re-ranking. Una semilla por brazo. | [Reporte de #120](../reports/f120/README.md), [frontera](../reports/f120/reranking.md) | Sin re-ranking, γ = 0 tiene 1,81 pp menos de desajuste que γ = 0,5 (IC [−2,10, −1,50]; los tres grupos excluyen cero) y 0,0010 menos de nDCG. Con el mismo re-ranking (λ = 0,1 en ambos) el desajuste se iguala (−0,007 pp, IC [−0,037, 0,021]) y γ = 0,5 conserva 0,0012 más de nDCG. Con esta recompensa, el bootstrap no aporta a la mitigación. |
| E6 | Supervisión ponderada por recompensa inmediata. | #121 evaluada en validación completa, semilla 42. | [Reporte, métricas por grupo y bootstrap pareado](../reports/f121/README.md). | La recortada aplicada a la pérdida supervisada bajó el desajuste de 54,77% a 52,64% frente a SASRec y cumplió la tolerancia de calidad en los cuatro cortes. |
| E7 | SAC de Xin frente a SQN. | F10.9 completa: SAC con B y con la recortada de ADR-016 a presupuesto completo, validation, semilla 42. | [Comparación con la recortada](../reports/sac_comparison.md), [comparación completa B](../reports/sac_b_full_comparison.md), [guía](sac_xin.md) | Con la misma recompensa recortada, SAC-Bias baja el desajuste frente a SQN-B (−1,13 pp, IC excluye cero) y queda 2,5 puntos bajo SQN-Bias, pero no se separa de SASRec (−0,22 pp, IC incluye cero) y queda sobre WeightedCE (52,64). No pasa a la comparación central. |
| E8 | Resultados por grupo e historial, con intervalos pareados por usuario. | Pendiente F13.2/F16. | Por completar. | Contrastar H3 y documentar el alcance de una sola semilla. |
| E9 | Síntesis final con calidad, desajuste y costo. | Pendiente F14/F16. | Por completar. | Responder la pregunta original con el alcance permitido por los resultados. |

## 6. Conclusiones posibles según lo que ocurra

- SQN-Bias reduce la magnitud, conserva calidad y el efecto se sostiene entre semillas: evidencia
  favorable a H1 bajo este protocolo; precisar en qué grupos ocurre y qué pasa con el signo.
- El re-ranking funciona y SQN-Bias no: la recompensa probada es insuficiente; existe una alternativa
  efectiva de selección directa dentro de sus candidatos y restricciones.
- SQN-Bias funciona, pero gamma=0 o la supervisión ponderada lo igualan: la mitigación puede funcionar,
  con evidencia insuficiente de un beneficio adicional del bootstrap en estas condiciones.
- SAC mejora: evidencia sobre una variante de acoplamiento de la señal aprendida; distinguir su
  resultado del SQN-Bias original y ampliar las comprobaciones si pasa a ser el método central.
- El agregado mejora y un grupo empeora: describir el beneficio desigual; una mejora global no se
  convierte automáticamente en una mejora para todos los usuarios.
- No aparece una configuración con el compromiso acordado: la respuesta es negativa o limitada
  para la recompensa, datos y presupuesto evaluados; conservar los resultados y las limitaciones.

Estas son rutas de interpretación, no conclusiones ya obtenidas.

## 7. Puntos que deben seguir bajo revisión

1. **Recompensa por ítem y objetivo de lista.** Resolver la hipótesis de F8.2 con fórmula y ejemplos.
   Premiar ítems cercanos a la mediana individual puede concentrar la lista y no equivale por identidad
   a optimizar su mediana. Explicar el vínculo y someterlo a prueba.
2. **Alcance de la mediana.** Una lista puede coincidir con la mediana del historial y conservar extremos
   muy distintos. Para diez valores, los dos centrales fijan la mediana. Ejemplo conceptual, no resultado:
   cuatro valores 10, dos valores 100 y cuatro valores 10.000 tienen mediana 100. Interpretar las mejoras
   como reducción del desajuste de mediana y revisar ejemplos de listas antes de afirmar calibración
   completa. [Lesota et al.](https://arxiv.org/pdf/2108.06973) distingue medidas centrales y distribucionales.
3. **Largo plazo y datos offline.** Las recomendaciones nuevas no generan respuestas observadas de
   usuarios. Gamma contrasta el mecanismo de entrenamiento; no prueba que cambien sus gustos o que
   mejore su satisfacción futura real. Cambiar gamma también afecta la escala de valores: usar F9.
4. **Selección y candidatos.** Un pool restringido limita lo que el re-ranking puede corregir. Documentar
   N, transformación de scores, presupuesto de búsqueda y diferencias entre pools de modelos. Separar
   falta de candidatos adecuados de una limitación del optimizador.
5. **Historial y relevancia observada.** El historial es nuestra referencia operacional y está influido
   por exposición previa. Las métricas de calidad regional tampoco observan canciones relevantes que
   el usuario nunca encontró. Mantener esta limitación en el alcance de las conclusiones.

Estos puntos no añaden métricas ni familias de experimentos al acuerdo vigente. Cualquier cambio
metodológico se discute y registra en un ADR y en el plan antes de ejecutarse.

## 8. Cómo actualizar este documento

Al obtener un hallazgo importante, actualizar el registro de evidencia y los párrafos o hipótesis
afectados. Mantener separadas observación, interpretación y próximo paso. Registrar también efectos
nulos, fallos de estabilidad y resultados contrarios a la hipótesis.

- Enlazar el reporte generado por código y el identificador de corrida; incluir semilla, configuración,
  versión del código/datos y corte val/test, mediante el artefacto correspondiente.
- Si hay cifras, referirlas a su fuente reproducible; no editar los reportes numéricos a mano.
- Distinguir piloto, resultado de una semilla, resultado replicado y selección en validation.
- Especificar efecto global, por grupo, calidad y cambios de signo; declarar restricciones incumplidas.
- Las decisiones metodológicas se registran en ADR/bitácora; los estados de tareas en YAML y Project.
  Este documento explica por qué la nueva evidencia cambia o mantiene el argumento.

Plantilla breve para agregar un hallazgo:

```markdown
### Hallazgo: [título concreto] — [fecha]
- Hipótesis/registro afectado: [H1 / E4 / ...]
- Evidencia: [reporte y corrida, código/datos, configuración, val/test, semillas]
- Observación: [qué ocurrió, incluida incertidumbre y casos indefinidos]
- Calidad y usuarios: [criterio de calidad, grupos, quintiles y efectos opuestos]
- Interpretación: [qué permite concluir y qué queda abierto]
- Cambio al hilo: [párrafo/hipótesis actualizado o razón para conservarlo]
- Próximo paso: [issue existente o decisión pendiente]
```

## 9. Historial de revisión del argumento

| Fecha | Cambio | Evidencia o motivo |
|---|---|---|
| 2026-11-23 | Registro inicial del hilo, hipótesis, rutas de conclusión y pendientes. | Acuerdo con Elias tras feedback RL/RSYS; pregunta original y suite/re-ranking acordados en ADR-010. |
| 2026-11-23 | Se separa implementación de entrenamiento y se aclara el cierre de F4.6 con modelos disponibles. | Elias implementa; Carlos/Diego ejecutan. F5.6 #126 y F10.10 #127 descomponen trabajo existente; alcance científico preservado. |
| 2026-11-23 | F4.6 implementada y verificada: suite final, cohortes fijas y reportes desde listas existentes. | Reporte de validation enlazado en E1; no se ajustaron decisiones con test. |
| 2026-11-24 | Implementaciones #118/#119/#122 verificadas y referencia adicional #129 registrada. | ADR-011 y docs/handoff_carlos.md; entrenamientos completos y frontera pendientes. |
| 2026-11-26 | E3 pasa a evidencia: frontera del re-ranking en validation y λ elegido para SASRec y SQN. | [reports/reranking.md](../reports/reranking.md); grilla fijada antes de los resultados en config/rerank_frontier.yaml. |
| 2026-11-27 | GRU-CE (F5.6) se agrega a E1. | Corrida completa en validation registrada en docs/gru_ce_baseline.md; reporte final regenerado sin cambios en las cifras previas. |
| 2026-11-28 | E4: la simétrica al 15% a presupuesto completo tampoco mitiga; resultado negativo para H1 con las dos candidatas. | [reports/f64_full](../reports/f64_full/README.md); una semilla, solo validation. |
| 2026-11-29 | E7 completa: con la recortada, SAC no supera a SASRec ni al control ponderado; no pasa a la comparación central. | [reports/sac_comparison.md](../reports/sac_comparison.md); una semilla, solo validation. |
| 2026-11-29 | E5 completa: con la recortada, γ = 0,5 aumenta el desajuste frente a γ = 0 (pareado) y el re-ranking borra la diferencia. H4 no tiene apoyo para la mitigación. | [reports/f120](../reports/f120/README.md); una semilla por brazo, solo validation. |
| 2026-11-28 | #64 cerrada: la recortada al 15% queda congelada para los controles (#120, #121, #125). | [ADR-016](decisions/ADR-016-configuracion-sqn-bias-controles.md); elegida en validation, sin leer test. |

### Hallazgo: SQN de referencia mantiene el desajuste al medir magnitud individual — 2026-11-23

- Hipótesis/registro afectado: E0/E1 y motivación de H1; la recompensa anti-sesgo aún no se ha probado.
- Evidencia: [final_metrics_val.md](../reports/final_metrics_val.md), `manifest.json` y
  `paired_comparisons.csv` del directorio de artefactos indicado allí. Se reevaluaron listas guardadas,
  con perfiles de train y el mismo protocolo; las métricas antiguas conservaron sus valores.
- Observación: SQN de referencia mejora levemente la calidad y aumenta la magnitud del desajuste
  respecto a SASRec. Los puntos por grupo también aumentan; el intervalo pareado para mainstream
  incluye cero. No se interpreta el bootstrap por usuario como réplica de entrenamiento.
- Interpretación: incorporar SQN sin señal anti-sesgo no produjo mitigación bajo la medida acordada
  en estas corridas. Se mantiene la motivación de definir y probar explícitamente la recompensa.
- Cambio al hilo: E1 pasa de pendiente a evidencia disponible para los modelos actuales.
- Próximo paso: auditoría #119, recompensa #50, variantes/controles y réplicas #70, según dependencias.

### Hallazgo: referencia y alcance de las nuevas implementaciones — 2026-11-24

La auditoría confirma una diferencia material de razón de recompensas: B usa razón dos y el paper prescribe cinco. Se conserva B como adaptación de la misma familia de señal, ajustada por decisiones de investigación y validation. C se consideró inicialmente y luego fue descartada explícitamente por Elias; #129 no se ejecutó y no bloquea el estudio.

El baseline adicional es GRU-CE adaptado, no réplica literal GRU4Rec; se justifica como contraste recurrente con el mismo protocolo y CE. El optimizador usa q y logits raw para desempates consistentes, incluidos ceros de softmax por precisión. Evidencia, límites y comandos están en ADR-011 y los reportes enlazados. Estas verificaciones no completan H1 ni la frontera de validation.


### Ajuste de alcance y handoff — 2026-11-24

Por decisión de Elias se descarta entrenar C y se mantiene B como base de relevancia. El foco pasa a B frente a B con penalización de popularidad, conservando protocolos comparables. Los handoffs por persona están en handoff/. SAC de Xin comienza con investigación de formulación e integración; todavía no es una variante entrenada.

### Hallazgo: pérdida SAC verificada en código oficial — 2026-11-24

- Evidencia: [investigación de integración](research/sac_xin_investigacion.md) y JSON de procedencia; seis archivos oficiales inspeccionados, sin ejecución de código externo.
- Observación: el pseudocódigo y la figura difieren; los scripts oficiales suman TD a CE ponderada por Q con gradiente detenido. Hay diferencias de T/escala entre scripts.
- Interpretación: el crítico debe seguir aprendiendo. Q lineal puede cambiar de signo, por lo que la recompensa de mitigación requiere coordinación con Diego; no se aplican desplazamientos o recortes silenciosos.
- Cambio al hilo: se conserva H5 y la pregunta original. El re-ranking y la recompensa anti-sesgo siguen siendo componentes distintos; SAC por sí solo no introduce mitigación.
- Próximo paso: implementar #124, comprobar gradientes y transición, y evitar que la selección devuelva solo un checkpoint de warm-up. Luego #125, según sus dependencias. No hay resultados SAC todavía.

### Hallazgo: SAC operativo; signo/escala y calidad requieren piloto — 2026-11-24

- Evidencia: [guía SAC](sac_xin.md), ADR-012, tests/test_sac.py y reportes generados de
  [transición corta](../reports/sac_dry_run.md) y [warm-up mayor](../reports/sac_dry_run_warmup1000.md),
  con JSON de procedencia/configuración/semilla. Train y validation; no se utilizó test.
- Observación: se verifican arquitectura compartida, gradientes actor/crítico separados, crítico TD
  activo, transición entre fases, selección posterior a warm-up, recarga y re-ranking. Los hashes de
  SQN no cambian; el método y su configuración histórica se conservan.
- Comportamiento: ambos dry runs mantienen pérdidas finitas, pero hay Q negativos durante SAC incluso
  con recompensa B positiva. La última evaluación del dry run mayor pierde calidad respecto a la
  anterior; se conserva correctamente el mejor checkpoint. Las corridas tienen diferentes límites
  de ejemplos/presupuestos: su diferencia de Q negativos no aísla causalmente el efecto de T.
- Interpretación: funcionamiento del código y ausencia de NaN no demuestran estabilidad de calidad
  ni mitigación. No elegir un tratamiento de signo/escala silencioso ni afirmar superioridad de SAC.
- Cambio al hilo: E7 incorpora evidencia de implementación, no un resultado comparativo de H5.
  La recompensa anti-sesgo sigue siendo la intervención central y no está incorporada todavía.
- Próximo paso: #49/#50, #56/#57 y piloto #54; congelar T, presupuesto y ventana antes de #125.
  #127 implementa el control supervisado tras definir la señal. GRU-CE y frontera pueden avanzar ya.

### Hallazgo: SAC-B mejora frente a un control de igual presupuesto en el prepiloto — 2026-11-24

- Evidencia: [reporte generado](../reports/sac_b_pilot.md), JSON, CSV de métricas/grupos/quintiles y configuración; ADR-013. Solo validation y una semilla.
- Observación: ambos warm-ups de SAC mejoran los puntos de nDCG/Recall y magnitud del desajuste frente al control SQN acotado. T384 presenta el mejor punto de los dos. Las diferencias globales de calidad tienen IC bootstrap por usuario que excluye cero; T128 conserva incertidumbre en middle. No se interpreta esto como robustez entre entrenamientos.
- Control: mismo estado inicial, datos, presupuesto total, conteos por copia y ventana de selección. Hay pequeña deriva numérica en snapshots MPS previos al cambio de fase; no se afirma identidad bit a bit de la trayectoria GPU. La recarga reproduce las listas guardadas.
- Escala/signo: persisten pesos negativos al activar SAC. El porcentaje promedio de T384 abarca una ventana posterior y más corta; no implica por sí solo una mejora del crítico. Las curvas y gradientes se conservan para revisar este canal.
- Interpretación: evidencia preliminar favorable al canal de ponderación en H5 con B, sin señal anti-sesgo. La calidad y el desajuste de los modelos pequeños siguen lejos de las referencias ya entrenadas; no responde H1 ni demuestra mitigación competitiva.
- Referencia conservada: SQN-B completo ya estaba entrenado y se reevaluó solo como contexto en la misma cohorte; sus artefactos no cambian. Su presupuesto es distinto del control pequeño.
- Seguimiento: la configuración candidata se ejecutó después al presupuesto completo; ver el hallazgo siguiente. #49/#50 y escala siguen definiendo la intervención central. #125 permanece parcial para la comparación anti-sesgo.

### Hallazgo: la ventaja del prepiloto SAC-B no se traslada al presupuesto completo — 2026-11-24

- Hipótesis/registro afectado: H5/E7; H1 sigue pendiente de la intervención anti-sesgo.
- Evidencia: [comparación generada](../reports/sac_b_full_comparison.md), JSON/CSV y figura; [guía y manifiesto](sac_b_full_training.md). Corrida SAC_B_T384_seed42 de 20 épocas; misma arquitectura, B, gamma, muestras y máximo presupuesto que SQN-B. T384 fue elegido en el prepiloto; una semilla y solo validation.
- Observación: en la cohorte completa común, SAC-B reduce nDCG y aumenta la mediana del desajuste absoluto frente a SQN-B; ambos IC globales pareados excluyen cero. Recall global tiene IC que incluye cero. La reevaluación reproduce exactamente el nDCG en la muestra de selección de los tres checkpoints; SQN-B conserva sus hashes.
- Calidad y usuarios: SAC cumple el umbral acordado frente a SASRec globalmente y en cada grupo. El desajuste tiene puntos mayores en niche, middle y mainstream; el IC de middle incluye cero. La pérdida de nDCG es más clara en niche/middle; mainstream incluye cero. Los cortes por largo de historial no muestran una reducción uniforme y varios intervalos incluyen cero; no afirmar un efecto idéntico para todos los estratos.
- Estabilidad: aprendizaje y pérdidas finitas, sin explosión observada; calidad no monótona y checkpoint anterior a la última época. Pesos negativos al inicio de la fase ponderada, luego infrecuentes; Q crudo se conserva. Las curvas de CE/validación y el diagnóstico del crítico quedan separados.
- Interpretación: resultado desfavorable al beneficio adicional de SAC con B en esta configuración. No invalida la implementación ni demuestra que toda variante SAC falle. El bootstrap por usuario no cubre semillas, elección de T o selección de checkpoint en validation. B no contiene la señal explícita de mitigación y este contraste no responde H1.
- Cambio al hilo: E7 incorpora evidencia de presupuesto completo; no se promueve SAC a método principal por el prepiloto ni se cambia la pregunta original. El foco sigue en definir y probar la recompensa sensible al desajuste sobre B, con sus controles.
- Próximo paso: #49/#50, #56/#57, #54/#64 y control #127/#121; frontera #123 y comparación de #125 según dependencias. No ampliar el barrido SAC solo para obtener una mejora. #125 sigue in_progress.

### Interpretación de SAC-B: mecanismo y transferencia del warm-up — 2026-11-24

- Evidencia adicional de E7: [CSV pareado](../reports/sac_b_full_comparison_paired.csv), [configuración del prepiloto](../config/sac_b_pilot.yaml), [reporte del prepiloto](../reports/sac_b_pilot.md) e historia/configuración de la [corrida completa](sac_b_full_training.md). El nDCG regional de SAC sube en head y cae en middle/tail frente a SQN, con IC por usuarios que excluyen cero. Las regiones de ítems son distintas de los grupos de usuarios. Esto describe el patrón, sin demostrar correlación de Q con popularidad ni una causa del cambio.
- Límite de la calibración: el piloto tenía 128 actualizaciones por época y 768 totales. T384 correspondía a tres épocas y a la mitad del presupuesto. En la corrida completa hay 6811 por época y 136220 totales: 384/6811 equivale a unas 0,056 épocas, y 384/136220 al 0,28% del presupuesto. Se mantuvo T absoluto, pero no se verificó su adecuación con ese tamaño de entrenamiento. Esa diferencia no demuestra que T fuera insuficiente ni prescribe conservar el porcentaje del piloto.
- Hipótesis, no conclusión causal: activar la ponderación cuando Q aún es poco fiable puede modificar pronto la trayectoria; además, Q crudo cambia los pesos entre ejemplos y el balance supervisión/TD. La estabilidad numérica no valida que esos pesos favorezcan nDCG o el desajuste individual. Los negativos se vuelven infrecuentes y no hay evidencia para atribuirles por sí solos el resultado final. El [paper, sección 3.2](https://arxiv.org/pdf/2006.05779), motiva la fase SQN inicial por la inestabilidad temprana del crítico.
- Alcance: B distingue descubrimiento/re-escucha; no codifica explícitamente cercanía a la mediana histórica. El patrón con B no determina el resultado con otra recompensa: puede haber interacción entre señal y mecanismo. La comparación actual favorece mantener SQN como vía principal. Un piloto pareado SQN/SAC con la misma recompensa de mitigación, escala, datos y presupuesto sigue siendo una comparación útil de #125; se debe revisar signo/escala de Q y justificar T antes de fijar esa corrida. No se inicia otro entrenamiento ni se cambia la metodología con esta interpretación.

### Ajuste solicitado: dos candidatas de mitigación — 2026-11-24

Elias amplía el diseño de Diego a dos penalizaciones distintas, manteniendo B y la referencia al historial. [ADR-014](decisions/ADR-014-dos-candidatas-recompensa.md) fija cinco configuraciones de piloto: B compartida y dos intensidades por candidata. Las fórmulas/alphas aún no están seleccionados ni implementados. Carlos congela una candidata/alpha para controles y réplicas, con el criterio de calidad y desajuste ya acordado; un resultado negativo sigue siendo válido. El [control supervisado](control_supervisado_ponderado.md) pondera CE con la señal inmediata, sin Q/TD/bootstrap. Este cambio amplía la comparación de recompensas y no cambia la RQ ni aporta resultados nuevos.

### Exploración preliminar de dos recompensas — 2026-11-25

Elias contribuye a #50 por solicitud explícita, manteniendo a Diego como responsable. [Investigación con fuentes](research/recompensas_preliminar.md) y [reporte generado](../reports/reward_candidates_exploration.md). Se proponen desviación relativa recortada y distancia simétrica entre popularidades, ambas respecto al historial individual y con B fija. El diagnóstico de train muestra que igual alpha no implica igual castigo; se ilustra calibración por atenuación media de B. No selecciona pesos por rendimiento. Los contraejemplos confirman que costo por ítem y mediana de lista son objetivos diferentes; el re-ranking conserva su papel. La integración productiva, evaluación de modelos y selección siguen pendientes: F8.2 pasa a in_progress, no a done, y no cambia la RQ ni se utiliza test.

### 2026-11-26 · Señal por canción implementada

[ADR-015](decisions/ADR-015-recompensa-por-cancion.md) conecta el feedback de RL y el signo observado por grupo con dos penalizaciones continuas respecto al historial. La prueba corta verifica que ambas arquitecturas puedan consumir la recompensa y recargar su ranking. Falta medir el efecto en validación bajo el presupuesto común de #54.

### 2026-11-26 · Escala de las dos recompensas fijada antes de comparar rankings

El [sondeo de SQN con transiciones de train](../reports/f54_calibration/README.md) verifica que al igualar la atenuación media las dos formas producen pérdidas TD iniciales similares a cada intensidad. El castigo relativo sigue siendo mayor para descubrimientos sin reescucha y varía por grupo. Esto permite interpretar el próximo piloto en términos de calidad y desajuste respecto al historial. La evidencia actual cubre escala y estabilidad temprana.

### 2026-11-26 · Piloto de mitigación SQN en validación

El [piloto pareado](../reports/reward_study.md) completó las cinco configuraciones de ADR-014. Las cuatro señales redujeron el desajuste frente a SQN-B del mismo presupuesto en los tres grupos. La distancia simétrica fuerte consiguió el menor desajuste; la desviación recortada fuerte obtuvo el mayor nDCG y lo mejoró en cada grupo frente a B. Ninguna satisface el criterio de calidad frente a SASRec. El presupuesto de piloto ya deja al control B lejos del SASRec histórico. Con una semilla y checkpoints seleccionados en la misma validación, la comparación respalda un efecto local de la señal, mientras que la calidad competitiva a presupuesto completo sigue abierta.

### 2026-11-27 · La recortada al 15% mantuvo la calidad y aumentó el desajuste

Se entrenó la recompensa con α = 0,328683 desde cero con el presupuesto histórico de SQN-B. Completó las 20 épocas en 5 h 32 min y se eligió la época 16 según el nDCG de los 5.000 usuarios de seguimiento. La recarga reprodujo sus listas. En los 115.779 usuarios de validación, el nDCG pasó de 0,2047 a 0,2053 y se cumplió el criterio de calidad frente a SASRec en los tres grupos y globalmente. El desajuste absoluto respecto al historial subió de 55,68% a 57,09%. La mayor diferencia fue la de niche (+2,68 puntos porcentuales). El desplazamiento con signo también aumentó en cada grupo, en dirección a canciones más populares. [Protocolo y comparación pareada](../reports/f54_full/README.md).

Al mantener fijos los mismos 1.000 usuarios del piloto, la recompensa también aumenta el desajuste frente a B con el presupuesto completo. El cambio de personas evaluadas por sí solo resulta insuficiente para explicar la inversión del efecto. Al ampliar el entrenamiento cambiaron conjuntamente la muestra de entrenamiento y el número de actualizaciones. Este resultado cubre una sola semilla y una sola variante a presupuesto completo. Para #64, la recortada no satisface el objetivo conjunto. Carlos ya evaluó la selección directa por mediana en la misma cohorte. Reordenar las listas de SQN-B con λ = 0,1 redujo el desajuste de 55,7% a 2,2% y la caída relativa global de nDCG fue de 4,1%. La frontera y el criterio por grupo están en su [PR #135](https://github.com/carlosiskindacool/rsys-g10-proyecto/pull/135). [Comparación en cohorte fija](../reports/f54_full/pilot_users.csv).

### Hallazgo: el re-ranking por mediana mitiga fuerte dentro de la tolerancia de calidad — 2026-11-26

- Hipótesis/registro afectado: H2 y E3; contexto para H1.
- Evidencia: [reports/reranking.md](../reports/reranking.md), sus CSV y `reports/reranking_frontier.json`
  (hashes de checkpoints, candidatos, configuración y cohorte). Validation completa (115.779 usuarios),
  checkpoints SASRec y SQN-B existentes (una semilla cada uno), pool Top-100, grilla
  {0, 0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.3, 1} fijada antes de los resultados en
  `config/rerank_frontier.yaml`. Test no se leyó.
- Observación: en ambos modelos la mediana de |Δ_u| cae de forma monótona con λ y nDCG baja de forma
  gradual. Con la regla de ADR-010 se elige λ=0.05 para SASRec y λ=0.1 para SQN; sus caídas relativas de
  nDCG frente a SASRec quedan bajo el 5% en el global y en los tres grupos. La restricción que se activa
  primero en SASRec es por grupo (niche y middle en λ=0.1), no la global. La mediana con signo se acerca
  a cero y se estrecha su rango intercuartílico. La calidad regional baja sobre todo en head y algo en
  tail; middle casi no cambia. Los intervalos bootstrap por usuario excluyen cero en las
  diferencias globales de nDCG, Recall, magnitud y signo del desajuste frente a la base del mismo pool.
- Interpretación: el optimizador maximiza directamente la misma mediana que mide |Δ_u|, por lo que una
  reducción grande es esperable por construcción; el resultado informativo es su costo en calidad.
  Ajustar solo la selección de la lista, sin reentrenar, alcanza una mitigación central grande dentro
  de la tolerancia acordada. Eso fija una vara exigente para SQN-Bias: un entrenamiento con señal
  anti-sesgo tendría que mejorar este compromiso o complementarlo. La mediana no describe toda la
  distribución de popularidad de la lista (punto 2 de la sección 7), y λ no es comparable entre modelos
  porque q depende de cada uno.
- Calidad y usuarios: los tres grupos cumplen en el λ elegido; los niveles de calidad de base difieren
  entre grupos y no se interpretan como efecto causal del grupo.
- Cambio al hilo: E3 pasa de pendiente a evidencia en validation; H2 tiene su primer resultado.
- Próximo paso: aplicar el mismo componente y grilla a SQN-Bias, al control ponderado y a SAC cuando
  existan (#125, #68, #69); réplicas en F15. Ninguna decisión se revisa con test.

### Hallazgo: GRU-CE no alcanza a SASRec y desajusta más — 2026-11-27

- Registro afectado: E1 (baselines). No cambia H1 ni la comparación central entre B y B con penalización.
- Evidencia: [final_metrics_val.md](../reports/final_metrics_val.md) con sus artefactos y manifest, y el
  registro de la corrida en [gru_ce_baseline.md](gru_ce_baseline.md). Solo validation, una semilla y el mismo
  presupuesto y protocolo que SASRec. Los intervalos son bootstrap por usuario, no variación entre semillas.
- Observación: nDCG@10 0,1789 frente a 0,2030 (diferencia pareada −0,0241, IC [−0,0248, −0,0234]).
  La mediana |δ_u| sube de 54,8 % a 62,7 % (+7,95 puntos, IC [7,54, 8,39]) y la mediana con signo
  de 12,9 % a 40,8 %. La caída de calidad es mayor en niche (16,3 %) que en mainstream (7,7 %), y en
  tail que en head (nDCG regional −0,0177 frente a −0,0062). Ningún corte cumple la tolerancia de 5 %.
- Interpretación: con este presupuesto, el encoder recurrente recomienda más popular que SASRec y que el
  historial de cada usuario, sobre todo en usuarios niche. Como la mejor época fue la última, parte de la
  brecha puede deberse a que no convergió; el resultado describe GRU-CE con el presupuesto común, no su
  techo.
- Cambio al hilo: E1 incorpora el baseline recurrente. SASRec sigue como referencia de calidad y no
  cambia la regla de selección.
- Próximo paso: ninguno obligatorio para F5.6. Si el equipo quisiera aislar el efecto de la convergencia,
  sería una corrida aparte con presupuesto declarado de antemano, nunca elegido con test.

### 2026-11-28 · La simétrica al 15% tampoco mitiga: ninguna candidata cumple el objetivo conjunto

- Registro afectado: E4 y H1. Completa la comparación de las dos candidatas de ADR-014 a presupuesto completo.
- Evidencia: [reporte reproducible](../reports/f64_full/README.md), con manifiesto, CSV pareados y evolución por
  época. Recompensa `symmetric_ratio`, α = 0,53118, entrenada desde cero en la misma versión (`6dbac8a`) y con
  el mismo presupuesto que SQN-B y la recortada: semilla 42, 10.000 usuarios de train, 5.000 para elegir
  checkpoint, γ = 0,5, Double Q `swap`, máximo 20 épocas y paciencia 6. Paró por paciencia tras 19 épocas; se
  eligió la época 13 (contada desde 1). La recarga reproduce el nDCG y el 100 % de las listas de la muestra.
  Solo validation; test no se leyó.
- Observación: en los 115.779 usuarios, el nDCG queda igual que SQN-B (0,2045 frente a 0,2047; diferencia
  pareada −0,0002, IC [−0,0006, 0,0003]) y cumple la tolerancia frente a SASRec en los cuatro cortes. La mediana
  de |Δ_u| sube de 55,68 % a 58,75 % (+3,07 puntos, IC [2,78, 3,40]), más que con la recortada (+1,41). Sube en
  los tres grupos, más en niche (+4,05). La mediana con signo pasa de 15,4 % a 25,0 %: las listas se desplazan
  hacia canciones más populares que el historial.
- Interpretación: las dos fórmulas, distintas entre sí, conservan la calidad y empujan el desajuste en la misma
  dirección contraria a la buscada. En el piloto chico la simétrica fuerte era la de menor desajuste; a
  presupuesto completo es la de mayor. Una hipótesis, todavía no probada, es que el problema sea el canal: en
  SQN la recomendación sale de la cabeza supervisada, así que la penalización llega al ranking solo de forma
  indirecta, a través de Q y del encoder compartido. Una señal correcta por canción podría no traducirse en
  listas mejor calibradas por esa vía.
- Cambio al hilo: H1 tiene un resultado negativo con ambas candidatas en una semilla. SQN-B no se presenta como
  mitigación lograda. El re-ranking por mediana sigue siendo la única vía que redujo el desajuste dentro de la
  tolerancia (E3).
- Próximo paso: acordar con Diego la configuración de los controles (#120, #121, #125). Opción A: usar B en todos;
  es lo más barato (SAC-B ya está corrido) y diría si el mecanismo de entrenamiento cambia algo, pero nada
  sobre mitigación, porque B no tiene penalización. Opción B, recomendada: usar una penalización, porque los
  controles ponen a prueba justo la hipótesis del canal. En el control supervisado (#121) la penalización
  pondera directamente la pérdida de la cabeza que recomienda, y en SAC Q también pondera esa pérdida. Las
  réplicas con otras semillas (F15) siguen pendientes.

### 2026-11-28 · Configuración congelada para los controles (#64)

- Decisión: los controles usan la recortada al 15 % (α = 0,328683), según
  [ADR-016](decisions/ADR-016-configuracion-sqn-bias-controles.md). De las dos candidatas probadas a presupuesto
  completo, es la que menos aumentó el desajuste frente a SQN-B (+1,41 frente a +3,07 puntos) y la de mayor nDCG.
  Aplica a SAC frente a SQN (#125), γ = 0 frente a γ = 0,5 (#120) y la supervisión ponderada (#121).
- Por qué una penalización y no B: es la opción B de la sección anterior. Los controles ponen a prueba la
  hipótesis del canal, porque cambian cómo llega la penalización a la cabeza que recomienda.
- Qué no significa: la recortada no reduce el desajuste. H1 se informa como resultado negativo con ambas
  candidatas. Los controles responden si otro canal de entrenamiento cambia ese resultado.
- Límites: una semilla; el orden entre candidatas cambió entre el piloto y el presupuesto completo, y la
  diferencia entre ambas no se comparó de forma pareada. El checkpoint de la recortada está en la máquina de Elías.

### 2026-11-27 · Control supervisado ponderado implementado (#127)

Observación: `src/models/weighted_ce/` entrena SASRec con CE por ejemplo multiplicada por `r / mean(r)` del batch, sin cabeza Q, TD ni bootstrap. La transformación queda en `config/weighted_ce.yaml`: identidad, normalización por la media del batch, y error ante recompensas negativas, no finitas o suma de pesos cero. Las pruebas (`tests/test_weighted_ce.py`) verifican que pesos constantes reproducen la pérdida y los gradientes de SASRec, que B con α = 0 da pesos distintos (2/3 y 4/3) y que la recompensa consumida es idéntica a la de SQN. Una corrida corta con datos reales (`--dry-run`, recortada α = 0,2) terminó sin divergir, con pesos sin normalizar entre 0,8 y 2,0.

Interpretación: es una verificación de implementación, no un resultado. Con B=(1,2) y costo en [0,1], α < 1 garantiza recompensas positivas, así que la política de error no recorta ejemplos en las configuraciones calibradas.

Próximo paso: #121 entrena una sola configuración con la recortada al 15% fijada en ADR-016, con el presupuesto de SASRec, y compara calidad, desajuste y grupos en validación.

### 2026-11-28 · SQN-B es estable, pero Q no se aplana y el `max` sobreestima (#45)

Observación: el [resumen de estabilidad](../reports/stability_summary.md) reutiliza la instrumentación de SQN-B (B, γ = 0,5, Double Q `swap`, 10.000 usuarios, 20 épocas, semilla 42) sin entrenar. La corrida no diverge y L_Q baja de 1,01 a 0,44. Q(s,a) medio sube de 2,65 a 3,21 durante las 20 épocas: cruza la referencia E[r]/(1−γ) ≈ 3,05 y no se aplana; su p99 queda sobre la cota 4. El max Q_online(s') medio termina en 5,45 (1,36 × cota), con un gap online−target de 2,05. ‖∇L_Q‖/‖∇L_s‖ baja de 1,04 a 0,61 y el coseno es negativo en la mayoría de las sondas. En la muestra de selección, SQN-B supera a SASRec por +0,0011 de nDCG@10, menos que la diferencia entre dos semillas de SASRec en el protocolo corto (0,0014). En F6.4.1 con Double Q `swap`, el contenido de B frente a su placebo no se separa del ruido en nDCG, pero sí en %ΔMedian (−7,0 pp frente a +2,6 pp de ruido).

Interpretación: estabilidad no implica convergencia de Q; la sobreestimación del `max` sobre el catálogo persiste pese al Double Q. La ventaja de calidad de SQN-B sobre SASRec no se distingue del ruido con una semilla. La señal de B parece actuar más sobre el desajuste que sobre la calidad, condicionada a corridas cortas y una semilla por lado.

Próximo paso: #47 describe en ADR-004 cómo Q entrena el encoder compartido con esta evidencia; #70 aporta réplicas entre semillas.

### 28 de noviembre · Alcance del análisis final

Elías retiró las réplicas adicionales por semilla de la entrega para priorizar los controles y el análisis por grupo. Para las comparaciones centrales se usará la semilla 42. Los intervalos pareados describen la variación entre usuarios dados los checkpoints evaluados. La reproducibilidad del efecto entre inicializaciones queda como trabajo futuro. #71 incorpora los intervalos y el costo de las corridas.


### 2026-11-28 · El control ponderado reduce el desajuste frente a SASRec

WeightedCE bajó la mediana del desajuste absoluto de 54,77% a 52,64% en los 115.779 usuarios de validación. La reducción fue de 2,13 puntos porcentuales (IC95% de 1,85 a 2,39) y apareció en los tres grupos. El nDCG global pasó de 0,2030 a 0,2027. El grupo middle registró la mayor caída relativa de nDCG (0,31%), dentro del límite acordado de 5%. En esta semilla, aplicar la señal inmediata a la pérdida supervisada obtuvo menor desajuste que SASRec, SQN-B y SQN con la misma recompensa recortada. Cada contraste con SQN compara objetivos de entrenamiento distintos. El siguiente control del mecanismo es la comparación con SAC de Xin bajo la recompensa congelada. [Reporte reproducible](../reports/f121/README.md).

### 2026-11-29 · Con la misma recompensa, SAC baja el desajuste respecto de SQN, pero no supera a SASRec (#125)

- Hipótesis/registro afectado: H5 y E7.
- Evidencia: [reporte reproducible](../reports/sac_comparison.md). SAC de Xin con T = 384 y la recortada al 15 % de
  ADR-016; mismos datos, muestra, arquitectura, γ = 0,5, presupuesto máximo y regla de selección que SQN-Bias.
  Corrida `sac_clipped/full_T384_seed42`, 19 épocas con parada por paciencia, checkpoint de la época 13. Semilla 42,
  115.779 usuarios de validation; test no se usó.
- Observación: la mediana de |Δ_u| fue 54,55 %. Frente a SQN-B bajó 1,13 pp (IC95 % de −1,39 a −0,81) con
  0,0014 menos de nDCG. Frente a SASRec la diferencia global fue −0,22 pp, con un IC que incluye cero (−0,51 a 0,10).
  Sin pareo, SQN-Bias marcó 57,09 % y WeightedCE 52,64 %. Q se mantuvo acotado (media final 2,7), sin valores no
  finitos, y la fracción de pesos negativos del actor bajó de 6 % al activar SAC a menos de 0,1 %.
- Calidad y usuarios: cumple la tolerancia de 5 % global y en los tres grupos. El desajuste baja en middle
  (−1,19 pp) y mainstream (−0,51 pp), pero sube en niche (+1,12 pp, IC excluye cero) frente a SASRec.
- Interpretación: la misma señal produce efectos de signo opuesto según el mecanismo. En SQN, la recortada sube el
  desajuste; en SAC, que pondera la pérdida supervisada con Q, lo baja hasta el nivel de SASRec. Es compatible con
  la hipótesis del canal, pero el control más directo, la ponderación inmediata de #121, logra más con menos
  maquinaria. Con re-ranking, SAC-Bias llega a 2,21 %, similar a SQN-B (2,16 %) y por debajo de SASRec y WeightedCE, que se
  quedan en 6,3 %; el re-ranking domina el resultado en los cuatro modelos.
- Cambio al hilo: SAC no pasa a la comparación central y no corresponde la ablación de γ dentro de SAC. La regla de
  decisión se escribió después de ver las cifras y queda propuesta para el equipo.
- Próximo paso: integrar E6 y E7 en la síntesis (F14/F16). No se abre un barrido adicional de T, semillas ni
  recompensas para SAC.


### 2026-11-29 · Avance del control de γ (#120)

Carlos entrenó la recortada con γ = 0 bajo el protocolo de ADR-016. Pasó la tolerancia de calidad global y por grupo. En los 115.779 usuarios de validación, el desajuste pasó de 55,68% con SQN-B a 55,28% con γ = 0 (−0,40 pp, IC95% de −0,67 a −0,12). La corrida con γ = 0,5 obtuvo 57,09%. Cada brazo usa la semilla 42 y las dos corridas se hicieron en máquinas distintas. El siguiente paso es calcular el intervalo pareado entre brazos y repetir la comparación con el mismo reordenamiento. [Reporte de Carlos](../reports/f120/README.md) · [Checkpoint y listas de γ = 0,5](https://github.com/carlosiskindacool/rsys-g10-proyecto/releases/tag/f120-gamma05-seed42).

### 2026-11-29 · El bootstrap empeora el desajuste con la recortada y el re-ranking lo iguala (#120)

- Registro afectado: E5 y H4; también la hipótesis del canal de E4.
- Evidencia: [reporte reproducible](../reports/f120/README.md) y [frontera de re-ranking](../reports/f120/reranking.md),
  generados con `python -m src.report.f120_gamma --gamma05-eval data/processed/runs/f54_full/evaluation` tras correr
  la frontera con [reports/f120/rerank.yaml](../reports/f120/rerank.yaml) (la de F12.2; solo cambian los modelos).
  γ = 0,5 viene del [paquete de Elías](https://github.com/carlosiskindacool/rsys-g10-proyecto/releases/tag/f120-gamma05-seed42):
  checkpoint `b9b15c7f…` (igual al manifiesto de f54_full) y listas que reproducen sus cifras publicadas. Los dos
  brazos difieren solo en γ: misma recompensa (`7b5a98c3…`), presupuesto y selección, y el código de modelos, datos,
  evaluación y configuración es idéntico entre `6dbac8a` (γ = 0,5) y `b6ae6e3` (γ = 0). Solo validation; test no se leyó.
- Observación sin re-ranking (pareado por usuario, 115.779 usuarios, γ = 0 − γ = 0,5): mediana de |Δ_u| −1,81 pp
  (IC [−2,10, −1,50]); niche −3,07 [−3,66, −2,45], middle −1,67 [−2,17, −1,20], mainstream −1,28 [−1,74, −0,79].
  Mediana con signo −6,1 pp (de 20,6 % a 14,5 %). nDCG −0,0010 (IC [−0,0014, −0,0005]). Los dos cumplen la
  tolerancia de calidad frente a SASRec.
- Observación con el mismo re-ranking: la regla de ADR-010 elige λ = 0,1 para los dos. El desajuste queda en
  2,20 % en ambos (diferencia −0,007 pp, IC [−0,037, 0,021]; ningún grupo excluye cero) y γ = 0 tiene 0,0012
  menos de nDCG (IC [−0,0017, −0,0008]). La frontera de los dos modelos es casi la misma en toda la grilla de λ.
- Interpretación: con esta recompensa, propagar el valor en el tiempo (γ = 0,5) aumenta el desajuste en los tres
  grupos, más en niche, a cambio de una ganancia de calidad pequeña. Es coherente con la hipótesis del canal: la
  penalización empeora el resultado cuando pasa por el bootstrap de Q. El aporte del bootstrap es una observación
  offline sobre estas métricas, no una afirmación sobre efectos de largo plazo. Tras el re-ranking la diferencia de
  desajuste desaparece: la selección de la lista domina, como en SAC y en el control ponderado. Lo que queda del
  bootstrap es la diferencia de calidad, del orden de 0,001 de nDCG.
- Límites: una corrida por brazo, entrenadas en máquinas distintas (MPS no determinista). El bootstrap pareado mide
  variación entre usuarios, no entre entrenamientos, y F15 quedó diferida, así que no sabemos si una brecha de
  1,8 pp supera la variación entre semillas.
- Cambio al hilo: H4 no tiene apoyo como mecanismo de mitigación. En las métricas evaluadas, el bootstrap aporta
  algo de calidad y empeora el desajuste sin re-ranking; con re-ranking solo queda la calidad. H1 sigue negativa
  para SQN-Bias con γ = 0,5, y γ = 0 tampoco alcanza a SASRec (55,28 % frente a 54,77 %).
- Próximo paso: integrar E5 en la síntesis de ablaciones (F14, #69) y en el análisis estratificado (F13.2, #68).
