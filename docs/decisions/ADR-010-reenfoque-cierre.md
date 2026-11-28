# ADR-010 — Alcance de cierre y evaluación final

**Actualización del 28 de noviembre.** Las nuevas réplicas por semilla pasan a trabajo futuro. La evaluación final conserva el bootstrap pareado por usuario y el costo de las corridas. [Decisión de alcance](README.md#2026-11-28--una-semilla-en-la-entrega-final).

- Fecha: 2026-11-23.
- Decisiones solicitadas por Elias tras el feedback de RL/RSYS y la iteración de métricas.
- Suite implementada y verificada en validation; publicada para revisión en [PR #128](https://github.com/carlosiskindacool/rsys-g10-proyecto/pull/128).

> Actualización de alcance: [ADR-014](ADR-014-dos-candidatas-recompensa.md) amplía F8 a dos candidatas de mitigación y selecciona una para los controles. Las métricas y la pregunta se conservan.

## Pregunta original y papel de los experimentos

**¿Puede una variante de SQN con una recompensa sensible al sesgo reducirlo manteniendo calidad competitiva?**

Se conserva literalmente la RQ3 de `reports/entrega_1/propuesta.tex`. También se mantienen
las preguntas de diagnóstico de baselines, relación calidad–sesgo y diferencias entre
usuarios niche/middle/mainstream (RQ1, RQ2 y RQ2b). Los grupos de usuarios son el eje de
las conclusiones, controlando el largo de historial; no reemplazan la pregunta principal.

SQN con recompensa sensible al sesgo es el método central. SASRec es el backbone de las
ablaciones y se añade un baseline secuencial independiente. El re-ranking por mediana
aporta una comparación que actúa al seleccionar la lista. Gamma, supervisión ponderada
y SAC de Xin permiten interpretar el aporte del entrenamiento. Un resultado nulo o
desfavorable también responde la pregunta original.

No se modifica la capa de datos ni ADR-001 a ADR-008. Popularidad, perfiles y grupos
siguen calculándose solo con train. La entrada es train en validation y train+val en
test; el perfil de referencia permanece fijo en train en ambos cortes. Se declara el
test ya examinado en entregas anteriores y no se usa para ajustar nuevas decisiones.

## Suite final acordada

Para cada usuario u, H_u contiene los ítems distintos de su historial de train;
P(i) es el total de reproducciones de i en train. Sea m_u = mediana(P(i): i en H_u),
y sea L_u el Top-10 de descubrimientos, excluyendo todo lo escuchado antes del corte.

    delta_u = 100 * (mediana(P(i): i en L_u) - m_u) / m_u

Las medianas con cantidad par de elementos usan la media de los dos valores centrales.
Las reproducciones determinan P; los ítems del historial no se vuelven a ponderar por
el número de re-escuchas del usuario al calcular m_u.

| Medida | Agregación | Lectura y objetivo |
|---|---|---|
| Magnitud del desajuste | mediana_u(\|delta_u\|) | Porcentaje respecto al perfil; menor es mejor. Medida principal de mitigación. |
| Dirección del desajuste | mediana_u(delta_u), p25 y p75 | Positivo: más popular que el historial; negativo: menos popular. Referencia 0, sin flecha hacia abajo. |
| nDCG@10 | Media de los valores por usuario | Calidad observada y posición de los aciertos; mayor es mejor. |
| Recall@10 | Media de los valores por usuario | Fracción de descubrimientos relevantes recuperados; mayor es mejor. |
| nDCG@10 por región de ítems | Media entre usuarios con relevantes de esa región | Calidad observada en head, middle y tail, conservando posiciones del Top-10 completo; mayor es mejor. |
| Recall micro@10 por región de ítems | Aciertos regionales totales / relevantes regionales totales | Qué proporción de descubrimientos de cada región se recupera; mayor es mejor. Sustituye el nombre ambiguo hit_rate. |

mediana(|delta_u|) es distinta de |mediana(delta_u)|. El valor absoluto se toma por
usuario antes de agregar. Una mediana con signo cercana a cero puede coexistir con
grandes desajustes individuales. Se conservan los valores por usuario para visualizar
la distribución y comparar modelos de forma pareada.

Se retiran ARP, APLT, Catalog Coverage y Gini de exposición de la suite final, de sus
tablas y de la selección experimental. Se conserva código/evidencia histórica para
reproducir las entregas. JSD y nDCG ponderado por popularidad/IPS tampoco se incorporan.
La propuesta de selección de métricas de ADR-009 queda sustituida por este acuerdo.

## Fórmulas de calidad y agregación

Sea R_u el conjunto de descubrimientos relevantes del corte, L_u(r) el ítem recomendado
en posición r y d_r = 1/log2(r+1). La relevancia es binaria.

    h_ur = 1 si L_u(r) pertenece a R_u; 0 en otro caso
    DCG_u@10 = suma_{r=1..10} h_ur * d_r
    IDCG_u@10 = suma_{r=1..min(10, |R_u|)} d_r
    nDCG_u@10 = DCG_u@10 / IDCG_u@10
    Recall_u@10 = suma_{r=1..10} h_ur / |R_u|

nDCG/Recall globales y de cada grupo de usuario son medias entre sus usuarios elegibles.
Ambos toman valores entre 0 y 1. Para una región de ítems g, sea R_ug = R_u intersección g:

    DCG_ug@10 = suma_{r=1..10} 1[L_u(r) pertenece a R_ug] * d_r
    IDCG_ug@10 = suma_{r=1..min(10, |R_ug|)} d_r
    nDCG_ug@10 = DCG_ug@10 / IDCG_ug@10
    Recall_micro_g@10 = suma_u |L_u intersección R_ug| / suma_u |R_ug|

nDCG regional es la media entre usuarios con relevantes de esa región. Recall micro regional
es un cociente de totales y no la media de los recalls individuales. Al analizar un grupo
de usuarios o quintil, restringir la suma/media a ese subconjunto. Guardar aciertos y relevantes
regionales por usuario permite recalcular el cociente en cada remuestreo bootstrap pareado.
Los casos con denominador cero siguen las reglas de elegibilidad de la sección siguiente.

Para el desajuste, la mediana y los cuantiles con signo describen su dirección; la mediana
de los valores absolutos individuales describe su magnitud. Ejemplo conceptual: delta=-50%
y delta=+50% tienen mediana con signo 0%, pero mediana de magnitud 50%. No son resultados
experimentales. delta puede ir desde -100% hasta valores positivos sin cota superior;
la magnitud es no negativa. Menor magnitud es mejor; para el signo la referencia es cero.

## Regiones, grupos y elegibilidad

- Regiones de ítems: head/middle/tail se conservan según la masa acumulada de
  reproducciones de train, aproximadamente 50/30/20%; no son porcentajes del catálogo.
  Los ítems sin reproducciones en train tienen P=0 y región unseen separada: no se
  reclasifican como tail. Participan en calidad global y en la mediana de las listas;
  se informa su soporte por separado para no ocultar relevantes fuera de H/M/T.
- Grupos de usuarios: terciles niche/middle/mainstream de m_u, con el desempate
  determinista ya existente. Se reporta cada medida globalmente y por grupo.
- Control de historial: quintiles de cantidad de ítems distintos en H_u, definidos una
  vez desde train y compartidos entre modelos. Tablas grupo × quintil, con tamaños
  y cantidad de usuarios elegibles; sin inferir causalidad por pertenencia al grupo.
- Si m_u <= 0 o el historial está vacío, delta_u es indefinido: excluir solo de los
  agregados de desajuste e informar cuántos casos. No convertirlos en cero. Para el
  re-ranking, conservar el Top-K base y registrar el fallback.
- Si no hay relevantes para un usuario, sus medidas de calidad son indefinidas.
  En nDCG regional, excluir y contar usuarios sin relevantes de esa región. En Recall
  micro regional, un denominador total cero es indefinido, no un cero de rendimiento.
- nDCG regional: DCG usa solo aciertos de la región en sus posiciones originales;
  IDCG usa min(10, número de relevantes de esa región) aciertos en las primeras
  posiciones. No filtrar y compactar la lista antes de aplicar el descuento.
- No rellenar listas cortas con duplicados ni excluirlas de forma silenciosa: registrar
  su frecuencia y aplicar el mismo protocolo a todos los modelos. Los experimentos
  principales requieren diez candidatos elegibles.

Las medidas regionales evalúan relevancia observada en cada región; no sustituyen la
comparación de popularidad con el historial individual. Las métricas son resúmenes de
ese desajuste y no prueban que toda preferencia o distribución esté calibrada.

## Calidad competitiva y selección

Se fija una tolerancia de caída relativa de nDCG@10 de **5% frente a SASRec sin
mitigación**, globalmente y en cada uno de los tres grupos de usuarios:

    (nDCG_SASRec - nDCG_candidato) / nDCG_SASRec <= 0.05

Se aplica en validation antes de seleccionar reward, pesos o lambda. Entre puntos que
cumplen las cuatro restricciones, priorizar menor mediana(|delta_u|) global; en empate,
mayor nDCG global y luego menor complejidad. Reportar también el resultado por grupo,
incluido cualquier grupo cuyo desajuste empeore. Si ningún punto cumple, declararlo.
No modificar el umbral ni ocultar incumplimientos tras observar test. Si el baseline
de un estrato fuera cero, la caída relativa allí es indefinida y debe informarse.

La tolerancia es un criterio práctico predefinido, no una demostración estadística de
no inferioridad. Reportar intervalos bootstrap pareados por usuario para diferencias
de medias de calidad y diferencias de medianas del desajuste, manteniendo la misma
cohorte elegible. Separar esta incertidumbre de la variación entre semillas de
entrenamiento (F15). Las diferencias entre valores porcentuales de delta se expresan
en puntos porcentuales (pp); la caída de nDCG anterior es relativa.

El historial observado es la referencia operacional de sesgo de este proyecto.
También está influido por exposición previa; nDCG/Recall miden relevancia observada,
sin eliminar el sesgo de exposición del dataset. No se presenta popularidad inversa
como una propensión verificada ni como una corrección causal.

## Re-ranking alineado a la mediana

Elias eligió explícitamente desviación de mediana frente a composición/JSD. Para un
conjunto S de diez canciones, usar el objetivo:

    maximizar suma_{i en S} q_u(i) - lambda * |mediana(P(S)) - m_u| / m_u

q_u es una señal de relevancia estimada del modelo con transformación/escala fijadas
y documentadas; no se afirma que sea probabilidad calibrada ni nDCG real. El segundo
término es exactamente |delta_u|/100 de la lista. La salida se ordena por q_u. Lambda=0
debe reproducir la recomendación base dentro del pool y el mismo desempate.

Para K=10 se puede optimizar exactamente este objetivo aditivo **en un conjunto de
candidatos acotado**: ordenar candidatos por popularidad (desempate item_id), enumerar
las parejas que podrían ocupar las posiciones 5 y 6 por popularidad y completar cada
pareja con los cuatro mejores q anteriores y cuatro posteriores. Cada lista factible
tiene una pareja central; con esa pareja fija, la penalización no cambia al elegir
los mejores cuatro de cada lado. Esto incluye empates de popularidad. Se precomputan
las mejores completaciones y se comparan los objetivos de las parejas factibles.

Esta enumeración tiene un número cuadrático de parejas: F12.1 debe medir su costo en
validation y fijar un pool tractable antes de la evaluación completa. La verificación
de implementación requiere búsqueda exhaustiva en casos pequeños, lambda=0, empates,
ceros y scores extremos. No se promete costo viable sobre las 56.512 canciones.
Si se restringe a Top-N, la optimalidad solo cubre ese pool y se declara qué limita
la selección; no se puede introducir un ítem que no esté entre los candidatos.

Usar el mismo pool para comparar un modelo con y sin re-ranking, y un protocolo común
de generación de candidatos entre modelos; declarar cualquier diferencia entre sus
pools. Evaluar con la misma suite final. Regiones H/M/T se mantienen para analizar
calidad, sin cuotas de composición. Quedan fuera la enumeración de 66 composiciones,
JSD y cualquier afirmación de optimalidad para nDCG o preferencias reales.

Este baseline pregunta si la mitigación observada puede alcanzarse ajustando la lista
sin reentrenar. Permite contextualizar SQN y su combinación con re-ranking, manteniendo
la RQ original como centro del estudio. No se presenta como RL.

## Secuencia y tareas

- F4.5 (#116) registra esta decisión para revisión; F4.6 (#117) implementa solo la
  suite acordada y actualiza config/data.yaml, reportes y definiciones del paper.
- F5.5 (#118) implementa el baseline secuencial independiente y F5.6 (#126) lo entrena/valida. F6.5 (#119) audita el SQN
  sin mitigación y las adaptaciones de la recompensa de Xin.
- F8 define dos candidatas por ítem, justificadas respecto a la desviación de mediana
  de la lista, y selecciona una según ADR-014. No se atribuye a esas señales una optimización exacta
  del objetivo de lista. F9 fija escala y dos intensidades por candidata antes del piloto de cinco
  configuraciones; los controles posteriores usan la seleccionada.
- F12.1 (#122) implementa y mide el re-ranking por mediana. F12.2 (#123) obtiene una
  frontera inicial SASRec/SQN en validation antes de esperar todos los entrenamientos.
- F10 compara gamma=0 y gamma=0.5, un control supervisado ponderado sin Q y SAC de Xin.
  Gamma=0 en SQN no es algebraicamente la misma pérdida que CE ponderada.
- F7 reutiliza logs/placebos. Q estable no prueba mejor recomendación, y la recompensa
  fija del log no evalúa el desempeño de una política nueva.
- F13 analiza todos los modelos por grupo e historial; F14 sintetiza los mecanismos;
  F15 replica la comparación central; F16 responde la RQ original con la suite acordada.
  Escritura y póster pueden avanzar en paralelo con los experimentos.

## Variante aprobada: SAC de Xin

Self-Supervised Actor-Critic de Xin es una variante acotada, no Soft Actor-Critic.
F10.8 (#124) implementa el método y F10.9 (#125) lo compara con SQN. Reutiliza SASRec,
dos cabezas, Double Q, datos y evaluación. El actor pondera CE por ejemplo con Q
aprendido y gradiente detenido; el crítico continúa entrenándose por TD. El período
inicial SQN es parte del método, sin reabrir el barrido de warm-up descartado en F10.3.

Comparar con la misma recompensa, gamma, presupuesto y re-ranking por mediana.
Controlar signo/escala de Q y documentar adaptaciones al paper. Si SAC pasa a ser
el método central, comparar gamma dentro de SAC e incluir sus réplicas en F15.
Se admite su descarte documentado por inestabilidad.

## Registro y fechas

done con disposition: not_planned significa fuera de alcance, no experimento ejecutado.
Se conservan tareas y evidencia ya completadas. H2 se cerró administrativamente porque
hay feedback de la entrega; no se afirma revisión completa de ambos autores por los
registros de IA y la PR #113 queda intacta. El DOCX anterior es un plan histórico.

El 28 de noviembre es el objetivo interno solicitado, no modifica las entregas
académicas del 3 y 8 de diciembre. Medir una época por equipo para fijar el presupuesto.
Conservar muestras, actualizaciones y reglas de selección comparables. No se cambian
responsables existentes ni se asignan tareas nuevas sin acuerdo del equipo.

## Reparto operativo y cierre de F4

Reparto autorizado por Elias: concentra arquitectura/implementación; Carlos coordina evaluación,
selección y parte de las corridas; Diego mantiene recompensas/escala y las otras corridas.
F5.5 entrega código a F5.6 (#126); F10.10 (#127) entrega el control ponderado a
F10.7 (#121); F10.8 (#124) entrega SAC a F10.9 (#125). Réplicas y escritura tienen colaboradores
de los tres tracks, con un responsable principal por issue.

El contenido metodológico de F4.5 (#116) está documentado aquí y en el hilo lógico. Queda su
incorporación y revisión por PR; no depende de entrenamientos ni de cerrar la fórmula de recompensa.
No se marca cerrada mientras ese registro siga siendo local.

F4.6 (#117) implementa la evaluación extensible y la verifica con modelos/listas ya disponibles.
No exige entrenar previamente SQN-Bias, SAC o el baseline adicional: hacerlo bloquearía las corridas
que dependen de la propia evaluación. Las tablas completas de futuros modelos son de F13.2/F16.
La redacción final del paper incorpora las definiciones mediante F17; F4.6 entrega la fuente
metodológica y la guía reproducible. Los nuevos entrenamientos no se requieren para reevaluar
las listas ya guardadas de SASRec/SQN/baselines.

## Evidencia de F4.6

Implementación en `src/eval/final.py` y `final_statistics.py`, integrada con runner, persistencia
y validación de SASRec/SQN. Las salidas finales no incluyen métricas de exposición. Los generadores
históricos conservan compatibilidad explícita. Cohortes/quintiles fijos desde perfiles de train,
calidad regional, bootstrap de medias/medianas/cocientes y restricciones relativas por grupo
se verifican con ejemplos manuales, casos límite y pruebas de integración.

La reevaluación de listas existentes en validation está en
[el reporte generado](../../reports/final_metrics_val.md). nDCG, Recall y delta con signo coinciden
con sus valores históricos. La guía [evaluación final](../evaluacion_final.md) documenta el comando,
las definiciones para el cuerpo principal del paper y los artefactos. No se eligieron nuevas
recompensas ni hiperparámetros a partir de test. F4.5/F4.6 quedan implementadas/documentadas;
la integración formal sigue pendiente de revisión y merge de PR #128.
