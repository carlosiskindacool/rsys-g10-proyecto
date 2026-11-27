# Handoff para Carlos

Fecha: 2026-11-24. Leer primero [contexto compartido](README.md).

## Primero: pide contexto a tu agente

Antes de ejecutar o editar, copia esta petición a tu agente:

> Lee AGENTS.md, planning/README.md, planning/project_plan.yaml, docs/hilo_logico_investigacion.md,
> docs/decisions/README.md, ADR-010 y ADR-011, docs/data_layer.md, docs/evaluacion_final.md y mi archivo
> de handoff. Consulta también mis issues asignadas en GitHub: lee alcance, Definition of Done,
> estado y Relationships. Dame primero un resumen del estado ACTUAL del trabajo y del hilo lógico
> de la investigación: pregunta principal, comparación central, implementaciones disponibles,
> experimentos realmente ejecutados, pendientes y bloqueos. Distingue smoke, piloto, resultado
> completo y réplicas. Identifica diferencias entre lo que dicen GitHub, el YAML y los archivos.
> Propón qué tarea puedo comenzar ahora y sus comandos; no inventes resultados ni repitas trabajo
> ya implementado. Mantén la pregunta original y las decisiones acordadas.

No tomar el handoff como sustituto de las issues: releerlas antes de empezar y comprobar sus
dependencias. Registrar estados en YAML y Project con planning/plan.py. Los hallazgos importantes
van al hilo lógico, enlazando reportes/corridas reproducibles y separando observación e interpretación.

## Tu responsabilidad y orden de inicio

1. **#126: entrenar y evaluar GRU-CE**, implementado en #118. Lee docs/gru_ce_baseline.md y
   config/gru_ce.yaml. Haz una prueba breve en tu equipo, mide una época y acuerda presupuesto.
2. **#123: frontera de validation del re-ranking**, implementado en #122. Lee
   docs/reranking_mediana.md y sus reportes funcionales SASRec/SQN. Puedes avanzar este trabajo
   mientras corre GRU, vigilando memoria y cómputo del equipo.
3. Después del piloto de Diego (B más dos intensidades de cada una de dos candidatas), **#64** fija
   una candidata, alpha y escala de SQN-Bias para los controles; ver ADR-014. Luego
   **#120** contrasta gamma y **#125** compara SAC/SQN cuando Elias entregue #124 y sus dependencias
   estén completas. No implementar otra arquitectura ni elegir parámetros usando test.
4. **#68, #70 y #71** cubren estratificación final, réplicas y evaluación. Coordina las semillas
   entre los tres equipos; tu responsabilidad principal no significa entrenarlas todas tú.

**#129 fue descartada: no entrenar C.** B permanece como referencia de relevancia. #117 ya está
implementada: revisa su guía y reutilízala, sin volver a diseñar las métricas.

## Comandos disponibles

Desde la raíz del repo, entrenamiento breve para verificar entorno:

```bash
.venv/bin/python -m src.models.gru_ce.train --device cpu --n-users 30 --n-val-users 40 --limit 256 --batch-size 32 --max-epochs 1 --run-dir /tmp/gru_smoke_carlos
```

Para la corrida completa, con presupuesto/configuración revisados:

```bash
.venv/bin/python -m src.models.gru_ce.train
.venv/bin/python -m src.models.gru_ce.train --evaluate-run data/processed/runs/temporal/val/GRU_CE --cut val
.venv/bin/python -m src.report.final_metrics --cut val
```

El entrenamiento guarda la muestra de validation; el segundo comando produce las listas de la
cohorte completa en GRU_CE_eval. No sobrescribir directorios entre seeds. Las opciones de dispositivo,
seed y ruta están en --help; registrar los cambios respecto a la configuración inicial.

Prueba funcional del re-ranking y reutilización de candidatos:

```bash
.venv/bin/python -m src.rerank.run --model SASRec
.venv/bin/python -m src.rerank.run --model SQN
.venv/bin/python -m src.rerank.run --candidates data/processed/runs/rerank_smoke/val/SASRec
```

Esos comandos usan 64 usuarios y lambdas 0/0.1: verifican el componente, no completan #123.
Para la frontera, guarda una configuración con el pequeño rango de lambda acordado, N/cohorte
fijos y outputs separados. --limit 0 solicita cohorte completa; comenzar por medir costo.
Los snapshots permiten reutilizar scores/candidatos sin repetir inferencia por cada lambda.

## Qué resultados entregar

- Configuración y versión de código/datos, seed, hardware, tiempo y presupuesto.
- Checkpoint/logs y listas Top-K con métricas por usuario; resultados reproducibles desde código.
- En #123: nDCG frente a mediana del desajuste absoluto, signo y cortes por grupos; base y lambda0
  identificados. La regla de calidad es caída relativa de nDCG <=5% frente a SASRec global y en
  los tres grupos, seleccionando solo con validation. Si ningún punto cumple, informarlo.
- Diferenciar medias/medianas, bootstrap por usuario y semillas; no atribuir causalidad a grupos.
- Actualizar issue/Project/YAML y docs/hilo_logico_investigacion.md con evidencia, incluidos efectos nulos.

Para el paper y póster colaboras con Elias y Diego; revisar resultados y límites, no solo entregar números.

## Actualización SAC — 2026-11-24

#124 entrega SAC separado de SQN, probado en CPU/MPS y con dry runs. Revisa
[docs/sac_xin.md](../docs/sac_xin.md), ADR-012 y sus reportes antes de #125. Usa la extensión
`f10/sac-xin` o su integración; no reimplementar las cabezas ni la pérdida. #125 conserva sus
dependencias #64/#123. Puedes verificar el entorno con B mientras avanzan recompensas y frontera.

Antes de la comparación, fija T/presupuesto/ventana de selección comunes: el control SQN admite
`selection_start_update=N+1` sin cambiar su comportamiento por defecto. No comparar el resultado
del dry run con el SASRec ya entrenado: muestra y presupuesto difieren. El checkpoint final guardado
puede ser anterior al último paso; consulta `checkpoint_training_state`, además de `training_state`.
Los Q negativos persisten en los dry runs y la calidad no es monótona; revisa escala con Diego.

## Prepiloto B disponible — 2026-11-24

Elias ejecutó la calibración B previa de #125; ver [reporte](../reports/sac_b_pilot.md), [guía](../docs/sac_b_pilot.md) y ADR-013. El control pequeño no reemplaza al SQN-B completo, que ya está entrenado. T384 queda como candidato exploratorio; la configuración más larga está en config/sac_b_candidate.yaml y fue ejecutada posteriormente (resultado abajo). Sus muestras/arquitectura/presupuesto coinciden con la referencia SQN-B; gamma0.5 va explícito en el comando.

#125 sigue in_progress, con Carlos como owner y Elias colaborador de esta preparación. Mantener las dependencias de la comparación anti-sesgo/re-ranking/control; no cerrar la issue por este piloto. No asumir que la elección con B se transfiere automáticamente a otra recompensa.

## SAC-B completo finalizado — 2026-11-24

Elias completó SAC-B/T384: 20 épocas, seed42, mejor checkpoint en la 18. No duplicar esta corrida. [Resultados generados](../reports/sac_b_full_comparison.md) y [registro/reproducción](../docs/sac_b_full_training.md). En validation completa, SAC tiene menor nDCG y mayor desajuste que SQN-B; conserva calidad competitiva frente a SASRec según el criterio acordado. SQN-B original está intacto. #125 sigue parcial: falta señal anti-sesgo, control y re-ranking. Puedes continuar #126/#123; no promover SAC como método principal a partir del prepiloto pequeño.

## 2026-11-26 · Resultado del piloto para #64

[Reporte de #54](../reports/reward_study.md), [comparaciones pareadas](../reports/f54_pilot/paired.csv) y [huellas de checkpoints locales](../reports/f54_pilot/manifest.json). Las cinco corridas están en `data/processed/runs/f54/<case>/`. Ninguna variante satisface el criterio de calidad global y por grupo frente al SASRec de referencia. La recortada fuerte lidera en nDCG y la simétrica fuerte en magnitud del desajuste. Registrar en #64 que no hay una configuración admisible bajo el protocolo del piloto.
