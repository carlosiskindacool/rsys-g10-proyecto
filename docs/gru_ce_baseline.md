# Baseline recurrente GRU-CE — #118

Implementación independiente inspirada en [Hidasi et al.](https://arxiv.org/abs/1511.06939),
con el esquema generativo de [Xin et al.](https://arxiv.org/abs/2006.05779).
Es un baseline recurrente adaptado, no una réplica fiel ni una afirmación de rendimiento de GRU4Rec.
La implementación oficial de GRU4Rec también admite cross-entropy
(https://github.com/hidasib/GRU4Rec): CE no es, por sí sola, la diferencia entre ambos.
El nombre GRU-CE identifica la configuración de este proyecto, especialmente el entrenamiento por ventanas.
GRU4Rec completo sigue siendo una comparación diferente si el equipo decidiera exigir esa réplica.

La elección justifica un contraste recurrente frente al encoder de atención manteniendo el protocolo
del proyecto: ventanas de eventos (reescuchas incluidas), objetivo de descubrimiento, CE sobre catálogo
completo, exclusión del historial y validación temporal. Hidden state se reinicia por ventana, no hay
batches paralelos por sesión ni pérdida TOP1/BPR del método original. Se aprende embedding y salida
untied; padding se compacta conservando el orden y las ventanas vacías producen estado cero.

La arquitectura y presupuesto están en `config/gru_ce.yaml`. El modelo implementa state, item_scores,
candidate_scores y forward supervisado; el adaptador reutiliza SequenceStore/train_loop/evaluación,
guarda parámetros y permite reconstrucción desde config.json/model.pt. No se modifica la capa de datos.
Dimensión, capas y cantidad de parámetros quedan en los metadatos; no se afirma capacidad idéntica a SASRec.

## Verificación disponible

Pruebas de padding, gradientes, scores por candidatos, exclusiones y contrato de checkpoint en
`tests/test_gru_ce.py`. Se probó entrenamiento real CPU de una época, 30 usuarios de train, 256
ejemplos y 40 usuarios de validation; luego recarga y evaluación. Es un smoke funcional, sin conclusión
de calidad. Los artefactos de esa prueba están en `/private/tmp/gru-ce-118/{smoke,eval}`.
La corrida comparable completa (#126) está registrada abajo.

## Comandos para Carlos

```bash
python -m src.models.gru_ce.train
python -m src.models.gru_ce.train --evaluate-run data/processed/runs/temporal/val/GRU_CE --cut val
python -m src.report.final_metrics --cut val
```

El entrenamiento guarda la evaluación de la muestra de validation; el segundo comando produce las
listas de la cohorte completa en `GRU_CE_eval`, que la suite final descubre automáticamente. Medir una
época por dispositivo antes de lanzar la corrida completa, registrar versión/configuración/seed y
conservar presupuesto de actualizaciones y selección en validation. `--device cpu|mps|cuda|auto` permite
selección explícita. Para smoke usar `--n-users 30 --n-val-users 40 --limit 256 --batch-size 32
--max-epochs 1 --run-dir /tmp/gru_smoke`. No usar esa prueba para seleccionar hiperparámetros.

## Corrida comparable de validation (#126)

Ejecutada el 2026-11-26 sobre `main` en `9b36550`, con `config/gru_ce.yaml` sin cambios
(SHA-256 `2e9ba132…`) y `config/data.yaml` igual al de la auditoría. Es una sola semilla (42), no una réplica.

```bash
caffeinate -i sh -c '.venv/bin/python -u -m src.models.gru_ce.train --device mps && \
  .venv/bin/python -u -m src.models.gru_ce.train --evaluate-run data/processed/runs/temporal/val/GRU_CE --cut val --device mps'
.venv/bin/python -m src.report.final_metrics --cut val
```

- Datos y protocolo: los mismos que SASRec. Huella del split `acc206cba619c281738a7c159dc7bb50`,
  10.000 usuarios de train, muestra de validation de 5.000 usuarios con el mismo md5 que SASRec
  (`1bb1f0f4…`), protocolo ADR-007, exclusión de lo escuchado en train y W=50, lr 0,001, batch 512,
  seed 42, máximo 10 épocas y paciencia 3.
- Hardware y presupuesto: MacBook Air M4 de 24 GB, MPS. 6.811 pasos por época y 10 épocas
  (68.110 actualizaciones). El entrenamiento registró 6.474 s; con la evaluación de la cohorte
  completa, la corrida tomó 1 h 48 min de reloj. El modelo tiene 7.315.072 parámetros.
- Selección solo en validation: el nDCG@10 de la muestra subió en todas las épocas (0,0819 en la
  época 0 y 0,1795 en la 9). Se eligió la época 9, la última, sin early stopping. Por lo tanto el
  modelo **no convergió dentro del presupuesto**: está limitado por el mismo presupuesto que
  SASRec, cuya mejor época fue la 7. No se extendió el presupuesto, para conservar la comparabilidad.
- Artefactos: `data/processed/runs/temporal/val/GRU_CE/` (model.pt con SHA-256 `4cc987b5…`,
  config.json, history.json, listas y métricas por usuario de la muestra) y `GRU_CE_eval/` (listas y
  métricas por usuario de los 115.779 usuarios). La suite final los descubre sin cambios.
- Resultado en la suite final ([final_metrics_val.md](../reports/final_metrics_val.md)):
  nDCG@10 0,1789 frente a 0,2030 de SASRec; mediana |δ_u| 62,7 % frente a 54,8 %. No cumple la
  tolerancia de calidad de ADR-010: cae 11,9 % globalmente y entre 7,7 % y 16,3 % por grupo.
- Nota de metadatos: `GRU_CE_eval/config.json` hereda `users_md5` de la muestra de 5.000 usuarios
  aunque cubre la cohorte completa. La suite final valida la cohorte comparando los usuarios de las
  listas, así que esto no afecta a las cifras.
