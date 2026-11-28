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
La corrida comparable completa corresponde a Carlos en #126.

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
