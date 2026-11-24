# ADR-011 — Implementaciones y referencias para el handoff

Fecha: 2026-11-24. Alcance autorizado: #118, #119 y #122 en paralelo. Continúa ADR-010.

- Baseline: GRU-CE recurrente independiente adaptado al protocolo existente. No se etiqueta réplica
  GRU4Rec ni estado del arte. Arquitectura, pérdida y diferencias están en docs/gru_ce_baseline.md.
- Referencia SQN: B=(1,2) se conserva como adaptación de la misma familia de señal, con parámetros
  ajustados por decisiones de investigación y validation. La corrida C se descarta por decisión de
  Elias (2026-11-24); #129 queda not planned, no ejecutada. Se retira su bloqueo de F16. La comparación
  central conserva B y varía la penalización de popularidad, sin afirmar identidad numérica con el paper.
- Re-ranking: N=100 y softmax condicional al pool están declarados para la verificación funcional.
  La normalización depende del pool; lambda no se interpreta automáticamente igual al cambiar N
  o modelo. La optimalidad se refiere al objetivo aditivo en ese pool. La frontera completa y
  selección siguen en #123. Se usa score descendente/item_idx ascendente para base y lambda cero;
  puede diferir del desempate no estable del torch.topk histórico.

Las pruebas breves verifican funcionamiento, persistencia y costo; no equivalen a entrenamientos
completos ni prueban superioridad. Evidencia y comandos están en docs/handoff_carlos.md y los reportes
generados. El protocolo de datos y la pregunta original permanecen vigentes.

## Investigación SAC y publicación

Implementaciones y handoffs publicados en [PR #130](https://github.com/carlosiskindacool/rsys-g10-proyecto/pull/130), dependiente de #128. Suite completa final: 211 passed; plan check sin errores.

La [investigación SAC](../research/sac_xin_investigacion.md) accedió al código oficial: mantiene TD junto a CE ponderada y gradiente detenido, resolviendo la ambigüedad del algoritmo 2 en favor de la formulación prevista en ADR-010. Se documenta también la MSE completa local frente al medio error cuadrático de TRFL. Las opciones de optimizador, T y selección por fase son recomendaciones de implementación, todavía no resultados ni un nuevo barrido. #124 permanece in_progress.
