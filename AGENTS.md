# AGENTS.md

Instrucciones para agentes de código (Claude Code, Codex, Cursor, etc.) que trabajen en este repo.
Proyecto del grupo 10 de IIC3633 Sistemas Recomendadores: SQN para mitigar popularity bias en
Music4All-Onion. Pregunta, fases y estado: [`planning/project_plan.yaml`](planning/project_plan.yaml).

## Antes de empezar

1. `git pull`: el repo es compartido entre tres personas.
2. Identifica la issue de la tarea (`[F5.1] ...`). Si el trabajo no tiene issue, pregúntale a la persona antes
   de crear una. Lee su Definition of Done y sus dependencias (panel *Relationships*).
3. Si la tarea tiene dependencias abiertas, no la empieces sin consultarlo.
4. Lee [`planning/README.md`](planning/README.md) si es la primera vez, y
   [`docs/decisions/README.md`](docs/decisions/README.md) para las decisiones vigentes. Los ADR decididos son
   vinculantes: no los contradigas sin que la persona lo pida.
5. Si la tarea necesita datos y `data/processed/` no existe, constrúyelos con `make sequences` (descarga,
   tablas globales y secuencias temporales), `make temporal-split` (split temporal) y `make test` (split de H1). `data/` no se versiona. No corras
   `make all` salvo que la tarea sea reproducir H1: regenera los reportes entregados.
6. Si la tarea implementa o evalúa un modelo, lee [`docs/data_layer.md`](docs/data_layer.md): qué datos usar,
   cómo armar los ejemplos de entrenamiento y qué no hacer. La capa de datos es del track A; no la modifiques.

## Regla obligatoria: doble registro del avance

Todo cambio de estado de una tarea se registra **en los dos lugares**: la issue/Project de GitHub y
`planning/project_plan.yaml` (la representación versionada del plan maestro). `planning/plan.py` hace ambas
cosas a la vez; no edites el estado a mano en un solo lado.

**Al empezar una tarea**

```bash
gh issue edit <N> --add-assignee @me
python planning/plan.py status F5.1 in_progress    # YAML + Project (y la fase pasa a in_progress)
```

**Al terminar una tarea**, en la misma branch del trabajo:

```bash
python planning/plan.py status F5.1 done      # 1. marca done en el YAML y en el Project
python planning/plan.py unblocked --apply     # 2. pasa a ready lo que esta tarea desbloqueó
python planning/plan.py check                 # 3. debe terminar con 0 errores
```

4. Commitea el cambio de `planning/project_plan.yaml` **en el mismo PR** que el trabajo.
5. El cuerpo del PR lleva `Closes #<N>`. Al mergear, GitHub cierra la issue: issue cerrada y YAML `done`
   llegan juntos a `main`.
6. Comenta en la issue qué se produjo (archivos, cifras, figuras) si el PR no lo deja claro.
7. Si encontraste algo que el equipo debe saber (un hallazgo en los datos, una decisión o un ajuste del plan),
   anótalo en la bitácora de [`docs/decisions/README.md`](docs/decisions/README.md), bajo la fecha del día.
8. Si cambió cómo se usa algo (un comando, un módulo, el setup), actualiza `README.md` en el mismo PR.

El workflow `plan-check` falla si un PR cierra una issue cuyo estado en el YAML no es `done`, o si en `main`
hay una issue cerrada que el YAML no marca como `done`.

**Reglas del registro**

- Solo marca `done` con evidencia observable: código mergeable, tests que pasan, reporte o figura generada
  por código. Nunca por el nombre de un archivo.
- Trabajo parcial: deja la tarea en `in_progress` y comenta en la issue qué está hecho y qué falta. Usa
  `Refs #<N>` en el PR, no `Closes`.
- Las **fases** (parent issues `[F5]`) no se cierran solas. Ciérralas a mano cuando se cumpla su criterio de
  salida, con `python planning/plan.py status F5 done` y un comentario que cite la evidencia.
- Si una tarea se descarta o cambia de alcance, no la borres: ciérrala como *not planned*, márcala `done` en el
  YAML con una nota en `description`, y explica el porqué en la issue.
- Si `plan.py` no puede tocar el Project (falta el scope `project`: `gh auth refresh -s project`), actualiza
  el campo Status a mano en el Project y avísale a la persona.

## Reglas científicas

No las cambies sin que la persona lo pida explícitamente:

- La popularidad, los perfiles y los grupos se calculan **solo con train**. Test nunca se usa para elegir
  hiperparámetros, rewards ni arquitecturas: para eso está validation.
- Las decisiones ambiguas viven en `config/data.yaml`, no en el código.
- Toda cifra, tabla o figura de un informe sale de código del repo. No edites resultados a mano.
- No cambies la metodología del plan (métricas, protocolo, orden de las fases). Si encuentras una
  contradicción entre el plan y el código, regístrala en `discrepancies` del YAML y avisa.
- Las decisiones metodológicas se documentan en `docs/decisions/` y pasan por PR.

## Handoffs del equipo

Las instrucciones por persona están en [`handoff/`](handoff/README.md). Al retomar trabajo, consulta
el handoff correspondiente y las issues reales, y prepara un resumen del estado y del hilo lógico
antes de ejecutar. B es la base de relevancia vigente; C/#129 está descartada y no debe relanzarse.

## Hilo lógico y hallazgos de investigación

El argumento vivo del proyecto está en [`docs/hilo_logico_investigacion.md`](docs/hilo_logico_investigacion.md).
Léelo antes de interpretar resultados o proponer cambios a métricas, recompensas o experimentos.

- A medida que iteres, documenta allí los hallazgos importantes: mejoras, efectos nulos o negativos,
  diferencias entre grupos, fallos de estabilidad y observaciones que cambien una hipótesis o conclusión.
  Actualiza el registro de evidencia y los párrafos afectados; separa observación, interpretación y próximo paso.
- Enlaza el reporte generado por código y la corrida/configuración que respaldan el hallazgo. Distingue
  validation de test, pilotos de resultados replicados y bootstrap de variación entre semillas.
  Conserva las reglas científicas sobre resultados reproducibles y uso de test.
- Este documento mantiene el hilo del argumento. Las decisiones metodológicas siguen en `docs/decisions/`
  y los estados/dependencias en `planning/project_plan.yaml` y GitHub. Si un hallazgo exige cambiar el método,
  registra también la decisión y el ajuste del plan siguiendo las reglas vigentes.

## Convenciones

- Python con el entorno de `requirements.txt` (`.venv/`). Antes de abrir un PR, corre `pytest -q`.
- `data/raw/` y `data/processed/` no se versionan.
- Branches: `f<fase>/<tema>` (p. ej. `f5/sequential-encoder`); la issue sugiere una.
- Commits: conventional commits (`feat(f5): ...`, `fix(data): ...`, `docs(planning): ...`).
- No hagas commit ni push a `main` directamente: siempre por PR.
- **Nunca mergees un PR**, tampoco el tuyo: el merge lo hace siempre una persona del equipo.
