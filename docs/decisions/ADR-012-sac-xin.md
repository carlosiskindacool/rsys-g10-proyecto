# ADR-012 — SAC de Xin separado de SQN

Fecha: 2026-11-24. Implementación autorizada por Elias en #124; continúa ADR-010/011.

Se conserva SQN independiente. SAC reutiliza SASRec, dos cabezas y Double Q alternado, añadiendo
ponderación por ejemplo de CE mediante Q detenido. TD continúa entrenando el crítico. La consulta
del código oficial resuelve la diferencia entre figura y pseudocódigo del paper; fuentes y hashes
están en [la investigación previa](../research/sac_xin_investigacion.md).

Decisiones de implementación:

- Q crudo sin transformaciones silenciosas. La política configurable ante negativos permite
  aceptarlos/registrarlos o fallar explícitamente; no se aplica clipping ni cambio de reward.
- MSE TD completa y peso=1 por defecto, como el SQN local. Se conserva un Adam entre fases.
  Son adaptaciones declaradas frente a TRFL y los optimizadores por fase de los scripts oficiales.
- Warm-up de N actualizaciones completadas. Se conserva la ruta escalar SQN durante esa fase.
  El monitor separa CE, actor y TD, signo/escala de pesos y gradientes por fase.
- Selección solo desde N+1; warm-up no consume paciencia. Pesos de fin de warm-up y mejor checkpoint
  posterior se guardan por separado. Se admite la misma ventana en el control SQN sin cambiar su
  comportamiento por defecto. Una corrida sin checkpoint elegible queda incompleta.
- Configuración inicial T=1000 y dry run T=16 son puntos funcionales, no hiperparámetros finales
  seleccionados. No se abre una grilla de T. Fijar T/budget/ventana antes de #125 en validation.
- Se protege cualquier salida existente y se verifican hashes del SQN de referencia. La recarga
  cubre inferencia; resume exacto del entrenamiento queda fuera de #124 y no se anuncia como disponible.

Guía y comandos: [SAC](../sac_xin.md). Evidencia: pruebas de arquitectura/gradientes/transición y
reportes generados de [dry run corto](../../reports/sac_dry_run.md) y
[warm-up mayor](../../reports/sac_dry_run_warmup1000.md). No se modifica la capa de datos, las métricas,
la recompensa B ni el descarte de C. La comparación final y sus conclusiones pertenecen a #125.
