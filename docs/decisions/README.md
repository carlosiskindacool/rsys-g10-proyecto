# Decisiones y ajustes del proyecto

Registro de lo que vamos decidiendo como equipo. Hay dos tipos de entrada:

- **ADR** (*Architecture Decision Record*): una decisión metodológica, en un archivo propio
  (`ADR-NNN-tema.md`), con contexto, decisión y consecuencias.
- **Bitácora**: los ajustes de organización y de plan, por fecha, al final de este README.

El plan completo está en [`planning/project_plan.yaml`](../../planning/project_plan.yaml) y en el
[Project de GitHub](https://github.com/users/eayaach/projects/5).

## Decisiones

| ADR | Tema | Estado | Tarea |
|---|---|---|---|
| [001](ADR-001-baseline-dl.md) | Encoder secuencial DL (GRU4Rec vs SASRec) | **Pendiente** — comparación lista en [`docs/literature/sequential_baselines.md`](../literature/sequential_baselines.md) | F0.3 [#11](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/11) |
| [002](ADR-002-re-escuchas.md) | Re-escuchas: next-item vs discovery | **Pendiente** — discusión de equipo | F1.3 [#15](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/15) |
| [003](ADR-003-sesiones.md) | Uso de sesiones | Pendiente — después de 001 y F1.1 | F1.4 [#16](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/16) |
| [004](ADR-004-canal-q.md) | Canal de influencia de la señal Q | Pendiente — sale de F7 | F7.4 [#47](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/47) |
| [005](ADR-005-timestamps.md) | Timestamps anómalos y desempate | **Decidida** 2026-11-01 | F1.2 [#13](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/13) |

Los números 001–004 están reservados para las decisiones que el plan ya anticipa (sus issues apuntan a esos
nombres de archivo). Los enlaces de las pendientes funcionan cuando se escriba el ADR. Las decisiones nuevas
siguen desde 006.

## Pendientes para discutir

### ADR-001 — Encoder secuencial

La comparación completa está en [`docs/literature/sequential_baselines.md`](../literature/sequential_baselines.md).
La recomendación es **SASRec** entrenado con cross-entropy sobre los 56.512 ítems, con el esquema de SQN (un
estado → un siguiente ítem), y una GRU como plan B. Hay que decidir:

1. SASRec o GRU.
2. Esquema de entrenamiento: estilo SQN o pérdida en todas las posiciones. Esto último no cabe en memoria
   con CE completa.
3. Ventana de contexto: SQN usa 10 ítems; proponemos probar 50 y 200.
4. Pérdida: CE completa, la misma para el baseline y para SQN.
5. Hardware y tamaño de la muestra de usuarios: sugerido 10–20k.

Bloquea F5.1 (el encoder) y por lo tanto todo el camino a SQN: idealmente se cierra el 2 de noviembre.

### ADR-002 — Re-escuchas

~80% de los eventos son re-escuchas: 253M eventos sobre solo 50M pares usuario-track distintos. En H1
evaluamos con `exclude_seen=True`, es decir, solo descubrimiento: el modelo no puede recomendar algo que el
usuario ya escuchó en train. Para el modelo secuencial hay que decidir dos cosas por separado:

| Pregunta | Opciones |
|---|---|
| **Entrenamiento:** ¿las re-escuchas forman parte de la secuencia y del objetivo "siguiente ítem"? | (a) Sí, la secuencia real con repeticiones. (b) La secuencia real como contexto, pero el objetivo solo cuando el siguiente ítem es nuevo. |
| **Evaluación:** ¿qué cuenta como acierto en test? | (a) Solo ítems nuevos para el usuario (discovery, como H1). (b) Cualquier siguiente ítem, incluidas repeticiones (next-item). (c) Reportar ambas. |

Lo que cambia con cada opción:

- **Comparabilidad con H1 y con los baselines clásicos:** discovery coincide con H1; next-item no.
- **Sesgo de popularidad:** con next-item, gran parte de los aciertos son canciones que el usuario ya
  escucha, y las métricas de sesgo miden otra cosa que en H1.
- **Recompensa de preferencia (F8.5):** necesita re-escuchas como señal.

Bloquea F3.3 (baselines bajo split temporal), F5.3 (entrenamiento) y F8.5.

## Bitácora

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
- **F0.2:** comparación GRU4Rec vs SASRec terminada. La decisión (ADR-001) queda para el equipo.

**Cómo empezar a trabajar**

Setup, una vez por persona:

```bash
git pull
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
make all                                    # baja el dataset (2,6 GB) y reconstruye data/processed; tarda
gh auth refresh -h github.com -s project    # permiso para que plan.py toque el Project
.venv/bin/python planning/plan.py check     # tiene que terminar con "0 errores"
```

Flujo por tarea (detalle en [`planning/README.md`](../../planning/README.md)):

1. Asignarse la issue `[Fx.y]` y correr `python planning/plan.py status Fx.y in_progress`.
2. Branch con el nombre que sugiere la issue. Nada directo a `main`.
3. Al terminar: `plan.py status Fx.y done`, `plan.py unblocked --apply` y `plan.py check`. El cambio del
   YAML va en el mismo PR, con `Closes #N`.
4. Si usan un agente (Claude Code, Codex, Cursor), lee `AGENTS.md` solo y sigue la misma regla.

Reparto por track. Los tracks todavía no tienen dueño:

| Track | Carga hasta el Midterm | Puede empezar ya |
|---|---|---|
| A — Data + Evaluation | 32 puntos | **F1.1 secuencias (ruta crítica)**, F3.1, F2.3, F2.4 |
| B — Sequential + SQN | 34 puntos | F0.3 apenas el equipo decida; después F5.1 con datos sintéticos |
| C — Métricas + RL | 10 puntos | F0.1, F4.1, F4.2, F13.1; después apoyar a B en F6.2 (Q-head) |

Track C tiene poca carga para el Midterm: quien lo tome debería apoyar a B, que es el que define si SQN base
llega a tiempo.
