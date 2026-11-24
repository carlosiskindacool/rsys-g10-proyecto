# Entrenamiento completo SAC-B T384

Elias autorizó entrenar SAC con B, monitorear hasta terminar y compararlo con el SQN-B existente.
Es avance de #125; no completa todavía sus comparaciones anti-sesgo, control supervisado y re-ranking.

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

## Comparación posterior

Se selecciona el checkpoint según el mismo protocolo de validation. La comparación reevaluará los
checkpoints SAC-B, SQN-B y SASRec en la misma cohorte completa de validation, por bloques de historias
para limitar memoria; las referencias no se entrenan ni se sobrescriben. Verifica que la evaluación en
la muestra original reproduce el nDCG del checkpoint dentro de tolerancia numérica.

Reporte objetivo: `reports/sac_b_full_comparison.md`, con CSV/JSON/figura generados desde código. Usa la
suite final de ADR-010: calidad, magnitud/signo del desajuste, regiones, grupos y quintiles. Las diferencias
SAC menos SQN tienen bootstrap pareado por usuario, que no representa variación entre semillas. La regla
de caída relativa <=5% permanece anclada a SASRec global y por grupo.

La comparación es solo sobre B y validation; no usa test ni permite atribuir una mejora directamente a
una señal anti-sesgo que no se ha incorporado. Se informa el número real de épocas si hay parada temprana,
además del presupuesto máximo común y la elección previa de T en el piloto.
