# Calibración inicial SAC con recompensa B

La corrida SQN-B está entrenada y se conserva: 10.000 usuarios, 20 épocas, seed42, mejor checkpoint
de la época17. Este trabajo ejecutó un prepiloto con B autorizado por Elias, como avance parcial
de #125; la comparación final de Carlos mantiene sus dependencias.

Diseño y límites: [ADR-013](decisions/ADR-013-sac-b-pilot.md). Configuración:
`config/sac_b_pilot.yaml`. [Reporte generado](../reports/sac_b_pilot.md), con JSON, CSV y figura.

```bash
.venv/bin/python -m src.report.sac_b_pilot --device mps
.venv/bin/python -m src.report.sac_b_pilot_report --run-dir data/processed/runs/sac_b_pilot/v1
```

El piloto incluye un control SQN pequeño y SAC con T=128/384. Usa el mismo estado inicial,
batch512, muestras de 1000 usuarios train/val, 768 actualizaciones totales y selección desde385.
Los conteos por copia coinciden. Los snapshots de MPS presentan pequeñas diferencias numéricas
antes de cambiar de fase; el reporte conserva sus magnitudes. El control fue probado equivalente
bit a bit a SQN en CPU. Los intervalos pareados por usuario no sustituyen réplicas de entrenamiento.

Las nuevas corridas empiezan desde cero; no reemplazan el checkpoint SQN-B completo. Este se evalúa
en la misma cohorte como contexto de mayor presupuesto. Los datos y checkpoints del piloto quedan
en data/processed; los reportes exportados se versionan. Se reutilizan solo corridas completas de
idéntico spec/split/código; no hay resume exacto del optimizador ni sobrescritura de corridas parciales.

## Candidato para una corrida B más larga

T=384 fue el mejor punto observado entre las dos variantes del piloto en calidad y magnitud del
desajuste, con menor proporción negativa durante SAC. La calidad sigue siendo muy temprana y muy
inferior al SQN-B ya entrenado. No se afirma superioridad frente a ese modelo ni mitigación con B.
La elección es exploratoria y de una sola semilla; no congela T para otra recompensa o población.

Se deja `config/sac_b_candidate.yaml` para que el siguiente entrenamiento sea concreto y revisable:
misma arquitectura, B, gamma0.5, 10.000 usuarios de train, 5.000 de validation y máximo20 épocas como
la referencia SQN-B. La corrida autorizada terminó y fue comparada con SQN-B, sin usar test: [reporte](../reports/sac_b_full_comparison.md) y [registro/reproducción](sac_b_full_training.md). No duplicar ese entrenamiento completado.

```bash
.venv/bin/python -m src.report.sac_b_full_compare
```

La recompensa B y arquitectura están fijadas en el YAML; el wrapper completo registra gamma0.5 en el manifiesto.
El reporte estima presupuesto por actualizaciones y conserva el costo histórico de SQN-B. No son
tiempos garantizados: el piloto tuvo verificaciones concurrentes y distinto tamaño de validation.
Medir una época por equipo antes de repartir corridas. Revisar la primera fase y calidad de validation,
sin convertir Q positivo o una pérdida total menor en prueba de éxito.

Antes de la comparación anti-sesgo quedan #49/#50, #56/#57, #54/#64, #123 y el control #127/#121.
El entrenamiento B puede avanzar antes de definir esa señal, pero los modelos Bias necesitan una
recompensa definida y una nueva corrida registrada. No cerrar #125 con este prepiloto.

El resultado completo no conserva la ventaja del prepiloto: SAC-B queda por debajo de SQN-B en nDCG y por encima en desajuste. Es una observación con B y una semilla, no una decisión sobre la recompensa anti-sesgo pendiente.
