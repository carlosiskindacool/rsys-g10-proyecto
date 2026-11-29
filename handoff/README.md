# Traspaso del viernes 27 de noviembre

## Actualización del 28 de noviembre

Carlos finalizó GRU-CE y la corrida completa de la simétrica. La recortada y la simétrica conservaron la calidad y aumentaron el desajuste frente a SQN-B. Para #120, #121 y #125 se usa la recortada al 15% (α = 0,328683) con el protocolo y el checkpoint documentados en [ADR-016](../docs/decisions/ADR-016-configuracion-sqn-bias-controles.md). Las instrucciones del 27 se conservan como registro del traspaso. [GRU-CE](../docs/gru_ce_baseline.md) · [Simétrica](../reports/f64_full/README.md).

Para el cierre se usa una sola semilla (42) en las comparaciones centrales. El equipo prioriza #120, #121 y #125; #71 recoge la incertidumbre por usuario y el costo. Las referencias a réplicas en el traspaso original son históricas.

## Traspaso original del 27 de noviembre

[Carlos](carlos.md) lleva la elección de la recompensa, los baselines y la evaluación. [Diego](diego.md) asume las implementaciones y tareas abiertas que tenía Elías, además del control supervisado y el diagnóstico. Ambos comparten SAC, las réplicas, el póster y la entrega.

## Qué queremos responder

¿Puede una variante de SQN con una recompensa sensible al sesgo reducirlo manteniendo calidad competitiva? Comparamos la popularidad mediana del Top-10 con la del historial individual de entrenamiento. Reducir la mediana de las desviaciones absolutas frente a SQN-B indica que las listas están mejor ajustadas al historial. El criterio de calidad admite hasta 5% de pérdida relativa de nDCG@10 frente a SASRec, globalmente y en cada grupo de usuarios. [Métricas y definiciones](../docs/evaluacion_final.md).

| Evidencia disponible | Resultado que condiciona el siguiente paso |
|---|---|
| [Cinco SQN del piloto](https://github.com/carlosiskindacool/rsys-g10-proyecto/blob/6dbac8ad51ad220fe29710eab7a4c35fd1eb0dc7/reports/reward_study.md) | A igual presupuesto, las cuatro variantes redujeron el desajuste frente a B. La simétrica al 15% obtuvo el menor desajuste y la recortada al 15% el mayor nDCG. Ninguna alcanzó el umbral de calidad frente a SASRec en el piloto. |
| [Recortada al 15%, presupuesto completo](https://github.com/carlosiskindacool/rsys-g10-proyecto/blob/6dbac8ad51ad220fe29710eab7a4c35fd1eb0dc7/reports/f54_full/README.md) | En los 115.779 usuarios de validación, nDCG pasó de 0,2047 a 0,2053 frente a SQN-B, pero el desajuste subió de 55,68% a 57,09% y aumentó en los tres grupos. |
| [Reordenamiento de Carlos](../reports/reranking.md) | En el mismo corte, reordenar el Top-100 de SQN-B redujo el desajuste a 2,2% con una caída global de nDCG de 4,1%. La frontera está medida para SASRec y SQN-B. |
| [SAC-B completo](https://github.com/carlosiskindacool/rsys-g10-proyecto/blob/6dbac8ad51ad220fe29710eab7a4c35fd1eb0dc7/reports/sac_b_full_comparison.md) | SAC con B perdió calidad y aumentó el desajuste frente a SQN-B. Falta medir SAC con la misma señal que se fije para SQN en #64. |

Estos resultados corresponden a validación y a una semilla principal. El hilo lógico recoge la interpretación y los límites. Las issues #49, #50, #54, #56 y #57 documentan el trabajo de recompensas. La #123 documenta la frontera de reordenamiento. [Hilo de investigación con el experimento completo](https://github.com/carlosiskindacool/rsys-g10-proyecto/blob/6dbac8ad51ad220fe29710eab7a4c35fd1eb0dc7/docs/hilo_logico_investigacion.md).

## Desde qué versión trabajar

La frontera de Carlos entró en `main` por el PR #135. Los PR #136, #137 y #138 se integraron en ramas de experimentación encadenadas. La revisión `6dbac8a` contiene el entrenador de recompensas, el evaluador de la recortada y sus informes. Para implementar o entrenar con esas recompensas, partir de esa revisión o de una versión posterior que ya contenga esos archivos. Para la frontera, usar el código del PR #135. Las listas completas, datos procesados y checkpoints se guardan localmente. Antes de repartir una corrida, comprobar qué máquina dispone del split temporal y los checkpoints históricos. [Código de recompensas](https://github.com/carlosiskindacool/rsys-g10-proyecto/tree/6dbac8ad51ad220fe29710eab7a4c35fd1eb0dc7) · [Frontera integrada](https://github.com/carlosiskindacool/rsys-g10-proyecto/pull/135).
