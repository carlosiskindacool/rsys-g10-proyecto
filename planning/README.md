# Tracking del plan de investigación

Este directorio conecta el plan maestro (`docs/project_plan_master.docx`) con el trabajo en GitHub.

| Pieza | Para qué sirve |
|---|---|
| [`project_plan.yaml`](project_plan.yaml) | Representación versionada del plan: fases, tareas, dependencias, estados y número de issue. La leen personas y agentes. |
| [`plan.py`](plan.py) | Cambia estados en el YAML y en el Project a la vez, y verifica que el YAML coincida con las issues. |
| GitHub Issues | Una issue por fase (parent) y una por tarea (sub-issue), con dependencias `blocked by` / `blocking` reales. |
| GitHub Project **RL Popularity Bias — Research Plan** | Vistas de trabajo: Kanban, por fase, por owner, roadmap, bloqueadas y entrega actual. |
| Milestones | Solo entregas académicas: `H1 — Propuesta`, `H2 — Midterm`, `H4 — Póster`, `H3 — Paper final`. |

## Cómo se organiza

- **Fase → parent issue** `[F5] Baseline secuencial Deep Learning`. Contiene objetivo, motivación, entregables y
  criterio de salida.
- **Tarea → sub-issue** `[F5.1] Implementar el encoder secuencial elegido en PyTorch`. Contiene qué hacer,
  resultado esperado, Definition of Done, dependencias y branch sugerida.
- F0–F10 están descompuestas en sub-issues. F11, F12 y F14–F17 todavía tienen solo una checklist en la parent
  issue; se descomponen cuando se acerquen.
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
