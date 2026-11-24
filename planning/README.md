# Tracking del plan de investigación

Este directorio conecta el plan maestro (`docs/project_plan_master.docx`) con el trabajo en GitHub.

| Pieza | Para qué sirve |
|---|---|
| [`project_plan.yaml`](project_plan.yaml) | Representación versionada del plan: fases, tareas, dependencias, estados y número de issue. La leen personas y agentes. |
| [`plan.py`](plan.py) | Cambia estados en el YAML y en el Project a la vez, y verifica que el YAML coincida con las issues. |
| [`Hilo lógico`](../docs/hilo_logico_investigacion.md) | Argumento vivo, hipótesis y evidencia; se actualiza con hallazgos importantes. |
| GitHub Issues | Una issue por fase (parent) y una por tarea (sub-issue), con dependencias `blocked by` / `blocking` reales. |
| GitHub Project **RL Popularity Bias — Research Plan** | Vistas de trabajo: Kanban, por fase, por owner, roadmap, bloqueadas y entrega actual. |
| Milestones | Solo entregas académicas: `H1 — Propuesta`, `H2 — Midterm`, `H4 — Póster`, `H3 — Paper final`. |

## Cómo se organiza

- **Fase → parent issue** `[F5] Baseline secuencial Deep Learning`. Contiene objetivo, motivación, entregables y
  criterio de salida.
- **Tarea → sub-issue** `[F5.1] Implementar el encoder secuencial elegido en PyTorch`. Contiene qué hacer,
  resultado esperado, Definition of Done, dependencias y branch sugerida.
- F0–F10 y F12 están descompuestas en sub-issues. F11 y F14–F17 tienen una checklist en la parent
  issue; se descomponen cuando sea necesario.
- `[H1]` agrupa lo ya entregado en la propuesta, con evidencia en el repo. `[D-H2]` y `[D-H4]` son las entregas
  académicas que no son fases científicas.
- El id (`F5.1`) es el mismo en el título de la issue, en el YAML y en el campo `Phase` del Project.

## Estados

| Estado | Significado |
|---|---|
| `backlog` | Tiene dependencias abiertas o todavía no se prioriza. |
| `ready` | Todas sus dependencias están cerradas; se puede empezar. |
| `in_progress` | Alguien la está trabajando (debe tener owner). En una parent: parte de sus sub-issues ya está hecha. |
| `review` | Hay un PR abierto esperando revisión. |
| `done` | Cerrada con evidencia: PR mergeado, o código y reportes verificados en el repo. |

## Prioridades y esfuerzo

| Prioridad | Uso |
|---|---|
| `critical` | En la ruta crítica o bloquea una entrega. |
| `high` | Necesaria para la siguiente entrega. |
| `medium` | Importante, no urgente. |
| `low` | Opcional o condicional (p. ej. F10.4). |

`effort` usa 1, 2, 3, 5 u 8 puntos relativos (no horas). La ruta crítica del YAML es el camino más largo por
effort entre tareas abiertas.

## Dependencias

- Se modelan solo **bloqueos técnicos reales**, a nivel de tarea, con la relación `blocked by` de GitHub.
  Las dependencias de fase del plan maestro quedan en `plan_dependencies` del YAML y en el texto de la parent.
- Las issues con dependencias abiertas llevan el label `blocked`. Cuando se cierra la última dependencia de una
  issue, quítale `blocked` y pásala a `Ready` en el Project.

## Labels

`area:*` (data, evaluation, deep-learning, rl, research, writing), `priority:*`, `experiment` (corrida con
resultados a reportar), `blocked` y `bug`. Fase, track, esfuerzo y fechas viven en campos del Project, no en
labels.

## Flujo de trabajo y doble registro

```text
issue  ->  branch  ->  Pull Request  ->  merge  ->  issue cerrada
```

El avance se registra siempre en **dos lugares**: GitHub (issue + Project) y este YAML. Es una regla del repo
para personas y agentes ([`AGENTS.md`](../AGENTS.md)).

1. Asígnate la issue y corre `python planning/plan.py status F5.1 in_progress`. Actualiza el YAML y el campo
   Status del Project; si la fase estaba en backlog o ready, la pasa a in_progress.
2. Crea la branch sugerida en la issue: `f<fase>/<tema>`, por ejemplo `f5/sequential-encoder`,
   `f6/sqn-q-head`, `f8/reward-percentile`.
3. Al terminar, en la misma branch:
   `python planning/plan.py status F5.1 done`, luego `python planning/plan.py unblocked --apply` y
   `python planning/plan.py check`. El cambio del YAML va en el mismo PR que el trabajo.
4. Abre el PR con `Closes #<issue>` cuando complete la tarea entera. Si es avance parcial, usa `Refs #<issue>`
   y deja la tarea en `in_progress`.
5. Al mergear, GitHub cierra la sub-issue (el Project ya quedó en Done en el paso 3). **La parent issue no se cierra sola**:
   se cierra a mano, con `plan.py status F5 done`, cuando se cumple su criterio de salida.
6. Las decisiones metodológicas (re-escuchas, sesiones, baseline DL) también pasan por PR, como archivo en
   `docs/decisions/`.

El workflow [`plan-check`](../.github/workflows/plan-check.yml) lo verifica en cada PR y en cada push a `main`:
falla si un PR cierra una issue cuyo YAML no está `done`, o si hay una issue cerrada que el YAML no marca
como `done`.

`plan.py` usa `$GITHUB_TOKEN` o `gh auth token`. Para tocar el Project, el token necesita el scope `project`
(`gh auth refresh -s project`) y acceso al Project.

## Cómo actualizar el YAML

- Para cambiar estados usa `plan.py status`. Si cambia el owner o las dependencias de una tarea, actualiza la
  issue **y** el YAML en el mismo PR que hace el trabajo.
- Para una tarea nueva, agrégala al YAML con un id libre de su fase (`F6.5`), crea la issue `[F6.5] ...` como
  sub-issue de la fase y anota su número en `issue:`.
- No borres tareas descartadas: márcalas `done` con una nota, o ciérralas en GitHub como *not planned*.
- `discrepancies` registra diferencias entre el plan maestro y el estado real del repo. Si una se resuelve,
  anota cómo en lugar de borrarla.

## Tracks del equipo

| Track | Alcance |
|---|---|
| A — Data + Evaluation | split temporal, secuencias, EDA, baselines clásicos, evaluación |
| B — Sequential + SQN Core | baseline DL, encoder, SQN, Q-head, variantes arquitectónicas |
| C — Metrics + Rewards + RL Experiments | métricas nuevas, rewards, normalización, análisis de Q, infraestructura experimental |

Cada tarea trae un track sugerido. Los owners se asignan en GitHub (campo *Assignees*) cuando el equipo
reparta los tracks.

## Reparto operativo (2026-11-23)

| Persona | Responsabilidad actual |
|---|---|
| Elias (`eayaach`) | Track B e implementación/integración: baseline adicional, SAC, control ponderado y optimizador por mediana; documentación metodológica. |
| Carlos (`carlosiskindacool`) | Track A: suite de evaluación, fronteras y análisis; entrenamiento del baseline adicional, comparación de gamma/SAC y selección de SQN-Bias. |
| Diego (`dgolzm`) | Track C: recompensas, escala, piloto de pesos y entrenamiento del control ponderado; síntesis de resultados. |

`owner` identifica al responsable principal de seguimiento/cierre. `collaborators` agrega colaboradores
que también figuran como assignees en GitHub. En réplicas, paper y póster participan los tres.
Los repartos fechados en entradas históricas de la bitácora describen su fecha, no este reparto vigente.

Traspasos de implementación a ejecución:

- F5.5 (#118), Elias → F5.6 (#126), Carlos: baseline secuencial adicional.
- F10.8 (#124), Elias → F10.9 (#125), Carlos: SAC de Xin.
- F10.10 (#127), Elias → F10.7 (#121), Diego: control supervisado ponderado.
- F12.1 (#122), Elias → F12.2 (#123), Carlos: re-ranking por mediana.

Antes de repartir una corrida, entregar implementación probada, configuración y comando; registrar
versión del código/datos, seed y artefactos esperados. Medir una época por equipo antes de fijar
presupuesto, conservar número de actualizaciones y selección en validation comparables, y registrar
hardware/tiempo. Coordinar modelo × configuración × seed en un manifiesto para evitar duplicados.
F15 coordina las réplicas entre equipos. Las configuraciones cambian por los controles acordados;
los ejecutores conservan arquitectura y pérdida entregadas durante cada comparación.

F4.6 verifica la suite con modelos/listas disponibles y una interfaz extensible. Las tablas de todos
los modelos finales pertenecen a F13.2/F16; F4.6 no espera esos entrenamientos para cerrar.

## Alcance de cierre (2026-11-23)

Se mantiene la pregunta original: **¿Puede una variante de SQN con una recompensa sensible al sesgo
reducirlo manteniendo calidad competitiva?** Los grupos niche/middle/mainstream y el control por largo
de historial guían las conclusiones. El alcance actual está en `project_plan.yaml` y
[ADR-010](../docs/decisions/ADR-010-reenfoque-cierre.md); el DOCX anterior es histórico.

Suite acordada con Elias en #116 (F4.5): mediana de la magnitud del desajuste individual respecto al
historial, desviación con signo y su distribución, nDCG/Recall@10 y calidad por regiones de ítems.
Se retiran ARP, APLT, Coverage y Gini de las nuevas tablas. F4.6 (#117) implementó y verificó la decisión con los modelos disponibles.
F12 compara un re-ranking que penaliza directamente la desviación absoluta de mediana; se elimina
el objetivo composicional y su enumeración de 66 composiciones. No se incorpora JSD.

F10 conserva controles de horizonte, supervisión ponderada y SAC de Xin (implementación #124,
piloto #125). Son comparaciones para interpretar SQN dentro de la pregunta original.
`done` junto a `disposition: not_planned` significa cierre de alcance, no ejecución. El objetivo
interno es el 28 de noviembre; se conservan las fechas académicas. Cambios publicados para revisión en [PR #128](https://github.com/carlosiskindacool/rsys-g10-proyecto/pull/128).

La implementación y verificación de F4.6 se documentan en [la guía de evaluación final](../docs/evaluacion_final.md)
y [el reporte de validation generado](../reports/final_metrics_val.md). F4.5/F4.6 están completas en el
registro local/Project; su cierre en GitHub se realizará mediante el PR de integración.

Actualización del alcance de recompensas (2026-11-24): [ADR-014](../docs/decisions/ADR-014-dos-candidatas-recompensa.md) amplía F8 a dos candidatas con dos intensidades cada una y B compartida (cinco configuraciones iniciales). F11 selecciona una candidata/alpha para los controles posteriores. Los responsables y dependencias se conservan.
