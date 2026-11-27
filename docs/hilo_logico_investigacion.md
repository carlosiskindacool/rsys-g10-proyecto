# Hilo lógico de la investigación

Documento vivo para contrastar el argumento del proyecto con la evidencia que vayamos obteniendo.
Última actualización: 2026-11-24. Registro inicial solicitado por Elias; publicado para revisión en [PR #128](https://github.com/carlosiskindacool/rsys-g10-proyecto/pull/128).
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
Las réplicas de entrenamiento siguen pendientes antes de extender la conclusión.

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

Definimos una recompensa por ítem que combine la relevancia base con una señal sensible al desajuste
de popularidad respecto al usuario. La fórmula concreta sigue pendiente: esta narrativa no adopta
automáticamente una distancia, un signo ni una escala específicos.

Debe explicar qué se premia, cómo trata recomendaciones por encima y por debajo del perfil y por qué
podría mejorar el desajuste de la lista. Una señal local por canción no garantiza optimizar su mediana.
La hipótesis se prueba comparando SQN de referencia y SQN-Bias con condiciones comparables.

Controlamos escala antes del piloto, exploramos pocos pesos en validation y congelamos la configuración
candidata. Un piloto sin mejora también se registra; no se amplía el barrido hasta obtener un éxito.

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
protocolo de re-ranking comunes. Si se vuelve el método central, evaluar gamma y réplicas dentro de SAC;
una corrida piloto se declara preliminar. Su descarte documentado por inestabilidad es admisible.

No convertir estas comparaciones en un producto factorial completo: cada una responde una pregunta
acotada. Detalles de formulación: [Xin et al.](https://arxiv.org/pdf/2006.05779).

### Paso 6 — Construir las conclusiones desde los usuarios y su incertidumbre

Analizamos los modelos finales por niche/middle/mainstream y por largo de historial. Buscamos qué
grupos mejoran o empeoran, cuánto pagan en calidad y si la tendencia se conserva dentro de estratos
comparables. La calidad por regiones de ítems permite examinar los descubrimientos relevantes de
head/middle/tail; no reemplaza la referencia histórica individual.

Las réplicas de entrenamiento y el bootstrap pareado por usuario responden a fuentes de variación
diferentes y se reportan por separado. No presentar un intervalo sobre usuarios como robustez entre
entrenamientos. Las comparaciones reordenadas deben declarar los pools; diferencias entre pools
limitan atribuciones sobre selección y entrenamiento.

Trabajo: F13.2 (#68), F14 (#69), F15 (#70) y F16 (#71). F17 (#72) y el póster (#74) pueden redactar el
problema, método y estructura mientras se obtienen resultados.

## 4. Hipótesis a contrastar, sin resultados anticipados

| ID | Hipótesis o cuestión experimental | Qué debe mostrar la evidencia |
|---|---|---|
| H1 | La recompensa propuesta reduce el desajuste de SQN preservando calidad competitiva. | Comparación con referencia y SASRec, magnitud y signo, criterio de calidad, grupos y réplicas. |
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
| E2 | Auditoría del SQN de referencia. | F6.5 verificada; diagnóstico extendido F7.2/F7.4 pendiente. | [Auditoría generada](../reports/sqn_reference_audit.md) | B se conserva como adaptación razón dos; C descartada por decisión de Elias (#129, not planned); mitigación sobre B fija. |
| E3 | Optimizador y frontera del re-ranking por mediana. | F12.1 verificada; frontera F12.2 completa en validation (cohorte completa, una semilla por modelo base, λ elegido por modelo). | [Frontera](../reports/reranking.md); smokes [SASRec](../reports/rerank_optimizer_smoke_sasrec.md), [SQN](../reports/rerank_optimizer_smoke_sqn.md) | Seleccionar la lista dentro del pool reduce fuertemente la mediana de \|Δ_u\| dentro de la tolerancia de calidad: es la vara contra la que se mide SQN-Bias (H2). No prueba calibración de toda la distribución. |
| E4 | Recompensa, escala y SQN-Bias seleccionado en validation. | Pendiente F8/F9/F11. | Por completar. | Contrastar H1. |
| E5 | Gamma=0 vs gamma=0.5. | Pendiente F10.6. | Por completar. | Contrastar H4. |
| E6 | Supervisión ponderada sin Q. | Pendiente F10.10/F10.7. | Por completar. | Delimitar el aporte frente a una señal inmediata. |
| E7 | SAC de Xin frente a SQN. | F10.8 implementada/verificada con dry runs; comparación F10.9 pendiente. | [Guía](sac_xin.md), [dry run](../reports/sac_dry_run.md), [warm-up mayor](../reports/sac_dry_run_warmup1000.md) | Gradientes, fases y recarga verificados; Q negativos y calidad no monótona exigen calibración. Los smokes no responden H5. |
| E8 | Resultados por grupo e historial, con réplicas. | Pendiente F13.2/F15. | Por completar. | Contrastar H3 y robustez de H1/H2. |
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

### 2026-11-27 · Recompensa recortada a presupuesto completo

En validación con 115.779 usuarios y semilla 42, SQN con la recortada al 15% conservó el nDCG frente a SQN-B (0,2053 frente a 0,2047). El desajuste subió de 55,68% a 57,09%, con el mayor aumento en niche. La mejora de desajuste del piloto se invirtió también al comparar los modelos completos en los mismos 1.000 usuarios originales. La simétrica al 15% tuvo el menor desajuste en el piloto y su resultado a presupuesto completo sigue abierto en #64. [Reporte y comparaciones pareadas](https://github.com/carlosiskindacool/rsys-g10-proyecto/blob/6dbac8ad51ad220fe29710eab7a4c35fd1eb0dc7/reports/f54_full/README.md) · [Frontera de reordenamiento medida por Carlos](../reports/reranking.md).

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
