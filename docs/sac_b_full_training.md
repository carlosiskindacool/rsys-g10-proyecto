# Entrenamiento completo SAC-B T384

Elias autorizó entrenar SAC con B, monitorear hasta terminar y compararlo con el SQN-B existente.
La corrida y la comparación terminaron correctamente. Es avance parcial de #125; quedan sus comparaciones anti-sesgo, control supervisado y re-ranking. No duplicar esta corrida completada.

La corrida usa config/sac_b_candidate.yaml: B=(1,2), gamma0.5, T384, seed42, SASRec y Double Q existentes,
10000 usuarios train/5000 val, batch512, lr0.001, hasta20 épocas y paciencia6. No se cambian parámetros
durante la corrida. SQN-B se conserva y no se vuelve a entrenar.

```bash
caffeinate -i .venv/bin/python -u -m src.report.sac_b_full_train --device mps
caffeinate -i .venv/bin/python -u -m src.report.sac_b_full_compare --wait
```

El segundo proceso espera el cierre correcto del primero antes de evaluar. No iniciar otra copia de
la misma corrida: revisar el PID y estado guardados. No hay resume exacto del optimizador. Las salidas
existentes se protegen frente a sobrescritura y cualquier fallo queda registrado.

## Registro vivo

- Modelo y checkpoints: `data/processed/runs/temporal/val/SAC_B_T384_seed42/`.
- Registro: `data/processed/runs/sac_b_full/T384_seed42/`.
- `live.json`: estado, PID, contador de actualizaciones completadas, último batch/ventana de Q/pérdidas,
  último gradiente sondeado y métricas de validation redondeadas de stdout. La historia exacta se guarda
  al finalizar. El registro de progreso es observacional y fue probado sin cambiar los pesos SAC.
- `training.log`: salida completa de entrenamiento. `manifest.json`: configuración, código y hashes de
  SQN-B previos al entrenamiento. La configuración de datos se recupera de su hash/commit si cambia el repo.

El equipo se mantiene despierto durante los procesos. Leer la telemetría no modifica el método ni la
recompensa. Pérdida total, Q positivo o ausencia de NaN no sustituyen la calidad de validation.

## Comparación ejecutada

Se selecciona el checkpoint según el mismo protocolo de validation. La comparación reevaluó los
checkpoints SAC-B, SQN-B y SASRec en la misma cohorte completa de validation, por bloques de historias
para limitar memoria; las referencias no se entrenan ni se sobrescriben. Verifica que la evaluación en
la muestra original reproduce el nDCG del checkpoint dentro de tolerancia numérica.

Reporte generado: [sac_b_full_comparison.md](../reports/sac_b_full_comparison.md), con CSV/JSON/figura generados desde código. Usa la
suite final de ADR-010: calidad, magnitud/signo del desajuste, regiones, grupos y quintiles. Las diferencias
SAC menos SQN tienen bootstrap pareado por usuario, que no representa variación entre semillas. La regla
de caída relativa <=5% permanece anclada a SASRec global y por grupo.

La comparación es solo sobre B y validation; no usa test ni permite atribuir una mejora directamente a
una señal anti-sesgo que no se ha incorporado. Se informa el número real de épocas si hay parada temprana,
además del presupuesto máximo común y la elección previa de T en el piloto.

## Resultado y alcance — 2026-11-24

Se completaron 20 épocas y 136220 actualizaciones, con warm-up de 384. El mejor checkpoint fue el de la época 18; la historia exacta conserva la selección y sus contadores. Duración observada: 5,59 horas. Los tiempos no son un benchmark aislado de hardware/carga.

El [reporte generado](../reports/sac_b_full_comparison.md) evalúa los tres checkpoints sobre los mismos 115779 usuarios de validation. SAC-B obtiene menor nDCG y mayor magnitud del desajuste que SQN-B. Los IC pareados globales excluyen cero para esas dos diferencias; Recall global incluye cero. El desajuste aumenta en los tres grupos como estimación puntual, con IC que incluye cero en middle. SAC cumple el criterio de calidad frente a SASRec globalmente y en cada grupo, pero eso no demuestra mitigación.

Las curvas muestran aprendizaje y una calidad no monótona; no se observó divergencia numérica. Hubo pesos negativos al activar SAC y su frecuencia decayó, sin recorte ni normalización silenciosa. El piloto pequeño favorable no se trasladó a una ventaja con este presupuesto. Una sola semilla y la selección en validation limitan la inferencia; B no incorpora la intervención anti-sesgo.

La reevaluación reproduce exactamente el nDCG de selección de los tres checkpoints. SQN-B conserva sus hashes de modelo/config/historia. Suite completa: 245 tests; plan: 0 errores, aviso esperado de #124 pendiente de merge. Los checkpoints, listas por usuario, logs y manifiestos permanecen en data/processed; los reportes exportados se versionan.

#125 sigue in_progress. No se cambia la recompensa, la pregunta original ni el método central con este resultado. Próximos pendientes: #49/#50, #56/#57 y selección #54/#64; control #127/#121 y frontera #123 para la comparación completa.
