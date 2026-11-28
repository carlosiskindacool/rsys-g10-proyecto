# Handoff de Carlos · 27 de noviembre

## Actualización del 28 de noviembre

Carlos finalizó GRU-CE y la corrida completa de la simétrica. La recortada y la simétrica conservaron la calidad y aumentaron el desajuste frente a SQN-B. Para #120, #121 y #125 se usa la recortada al 15% (α = 0,328683) con el protocolo y el checkpoint documentados en [ADR-016](../docs/decisions/ADR-016-configuracion-sqn-bias-controles.md). Las instrucciones del 27 se conservan como registro del traspaso. [GRU-CE](../docs/gru_ce_baseline.md) · [Simétrica](../reports/f64_full/README.md).

Para el cierre se usa una sola semilla (42) en las comparaciones centrales. El equipo prioriza #120, #121 y #125; #71 recoge la incertidumbre por usuario y el costo. Las referencias a réplicas en el traspaso original son históricas.

## Traspaso original del 27 de noviembre

**Tu decisión principal es la #64.** La señal recortada al 15% conservó calidad a presupuesto completo y aumentó el desajuste. La simétrica al 15% fue la de menor desajuste en el piloto y su corrida completa sigue pendiente. Tú coordinas esa comparación y entregas a Diego la configuración que usará en los controles. [Issue #64](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/64) · [Resumen compartido](README.md).

## Para empezar con tu agente

> Revisa mis issues abiertas en GitHub y sus dependencias, el plan, el handoff de Carlos y el hilo lógico. Resúmeme qué pregunta estamos respondiendo, qué sabemos del piloto, la recortada completa y el reordenamiento y qué falta decidir en #64. Comprueba la revisión del código y los artefactos disponibles en mi máquina antes de proponer la primera corrida.

## Primera comparación

1. Recupera la versión con recompensas y verifica que tienes los datos y las referencias completas SQN-B y SASRec. Elige con Diego una sola máquina para la simétrica. Registra el responsable de la corrida, el commit, la semilla y el dispositivo en #64. [Versión del experimento](https://github.com/carlosiskindacool/rsys-g10-proyecto/tree/6dbac8ad51ad220fe29710eab7a4c35fd1eb0dc7).
2. Usa la simétrica ya calibrada con α = 0,53118, semilla 42, 10.000 usuarios de entrenamiento, 5.000 para elegir checkpoint, γ = 0,5, máximo 20 épocas y paciencia 6. En el Mac de Elías la recortada tardó 5 h 32 min. Usa un directorio vacío para el checkpoint y escribe el log fuera. [Configuración](https://github.com/carlosiskindacool/rsys-g10-proyecto/blob/6dbac8ad51ad220fe29710eab7a4c35fd1eb0dc7/reports/f54_calibration/rewards/symmetric_ratio_15pct.yaml) · [Protocolo](https://github.com/carlosiskindacool/rsys-g10-proyecto/blob/6dbac8ad51ad220fe29710eab7a4c35fd1eb0dc7/reports/f54_full/protocol.md).

```bash
.venv/bin/python -u -m src.models.sqn.train \
  --reward-config reports/f54_calibration/rewards/symmetric_ratio_15pct.yaml \
  --run-dir data/processed/runs/f64_full/symmetric_ratio_15pct \
  --n-users 10000 --n-val-users 5000 --max-epochs 20 --gamma 0.5 --double-q swap
```

3. Parametriza el evaluador antes de usarlo con esta corrida. La versión publicada fija `CASE`, la recompensa, la carpeta de evaluación y la del reporte a la recortada. Dale entradas y salidas propias a la simétrica, comprueba la recarga en los 5.000 usuarios y compara sobre los mismos 115.779 de validación. Reporta magnitud y signo del desajuste, nDCG y Recall globales y por grupo, y diferencias pareadas frente a SQN-B. [Evaluador actual](https://github.com/carlosiskindacool/rsys-g10-proyecto/blob/6dbac8ad51ad220fe29710eab7a4c35fd1eb0dc7/src/report/sqn_full_reward.py).
4. Deja en #64 una decisión reproducible con la candidata, α, identificador del checkpoint, resultados por grupo y limitación de una semilla. Si ninguna cumple el objetivo conjunto, registra el resultado negativo y acuerda con Diego qué configuración, si corresponde, servirá de referencia experimental para los controles.

## Qué puedes paralelizar y qué viene después

- **#126 · GRU-CE.** La arquitectura ya está implementada y el Project registra el entrenamiento en curso. Comprueba primero si existe una corrida completa en tu máquina. Entrega las listas y las métricas en la misma validación. [Guía y comandos](../docs/gru_ce_baseline.md) · [Issue](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/126).
- **#120 y #125.** Con la configuración de #64, coordina γ = 0 frente a γ = 0,5 y la comparación SAC/SQN. Diego colabora en #125. El SAC-B completo y la frontera #123 ya tienen reportes utilizables. [Control de γ](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/120) · [Comparación SAC/SQN](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/125).
- **#68, #70 y #71.** Lleva el análisis por grupo y quintil de longitud del historial, coordina con Diego las réplicas y reúne las conclusiones finales. Apoya a Diego en #72 y #74. Entrega a Diego el enlace al manifiesto de #64 para que pueda lanzar #121. [Análisis por historial](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/68) · [Réplicas](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/70) · [Evaluación final](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/71).
