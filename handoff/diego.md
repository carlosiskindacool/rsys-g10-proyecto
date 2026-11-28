# Handoff de Diego · 27 de noviembre

## Actualización del 28 de noviembre

Carlos finalizó GRU-CE y la corrida completa de la simétrica. La recortada y la simétrica conservaron la calidad y aumentaron el desajuste frente a SQN-B. Para #120, #121 y #125 se usa la recortada al 15% (α = 0,328683) con el protocolo y el checkpoint documentados en [ADR-016](../docs/decisions/ADR-016-configuracion-sqn-bias-controles.md). Las instrucciones del 27 se conservan como registro del traspaso. [GRU-CE](../docs/gru_ce_baseline.md) · [Simétrica](../reports/f64_full/README.md).

Para el cierre se usa una sola semilla (42) en las comparaciones centrales. El equipo prioriza #120, #121 y #125; #71 recoge la incertidumbre por usuario y el costo. Las referencias a réplicas en el traspaso original son históricas.

## Traspaso original del 27 de noviembre

**Puedes empezar hoy con #127 y #45.** Asumes las tareas pendientes de implementación e integración que tenía Elías. Las recompensas, sus intensidades, el piloto de cinco SQN y la corrida completa de la recortada ya tienen artefactos publicados. Carlos coordina la selección de la candidata y tú recibes la configuración para los controles. [Resumen compartido](README.md) · [Estado del piloto](https://github.com/carlosiskindacool/rsys-g10-proyecto/blob/6dbac8ad51ad220fe29710eab7a4c35fd1eb0dc7/reports/reward_study.md).

## Para empezar con tu agente

> Revisa las issues que tengo asignadas en GitHub, sus dependencias, el plan, este handoff y el hilo lógico reciente. Resume qué se implementó, qué mostró la recortada a presupuesto completo y qué conclusiones son posibles con una semilla. Identifica el primer cambio concreto para #127, qué logs sirven para #45 y qué información necesito de Carlos antes de entrenar #121.

## Implementación y diagnóstico

1. **#127 · Implementa el control supervisado ponderado.** Reutiliza el encoder de SASRec y calcula la pérdida de entropía cruzada por ejemplo. Define y guarda la transformación de la recompensa inmediata a un peso no negativo, su normalización y qué sucede con pesos nulos o recompensas negativas. Verifica que pesos positivos constantes recuperen la pérdida base, conserva el SQN previo y entrega una prueba corta, el comando y la configuración. Puedes validar el código antes de que Carlos termine #64. [Especificación técnica vigente para el método](https://github.com/carlosiskindacool/rsys-g10-proyecto/blob/6dbac8ad51ad220fe29710eab7a4c35fd1eb0dc7/docs/control_supervisado_ponderado.md) · [Issue con el responsable actualizado](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/127).
2. **#45 → #47 · Documenta la evidencia del mecanismo.** Resume pérdidas supervisada y TD, gradientes, recompensa y ruido a partir de los registros existentes. Luego describe en ADR-004 el estado, la acción observada, la transición y cómo Q entrena el encoder compartido mientras la cabeza supervisada genera el ranking. Señala qué conclusiones permiten las escuchas observadas sobre recomendaciones alternativas. [Diagnóstico](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/45) · [Formulación y límites](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/47).
3. **#121 · Entrena el control.** Cuando #127 esté verificada y Carlos registre la decisión de #64, congela recompensa, α y transformación a pesos. Entrena una sola configuración comparable y comparte checkpoint, listas, métricas por usuario y reporte por grupo. [Issue #121](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/121).

## Trabajo compartido y entrega

- **#125 y #70.** Colaboras con Carlos en la comparación SAC/SQN y en las réplicas. Acuerden semilla, versión, presupuesto, máquina y carpeta antes de entrenar para evitar duplicados. [SAC con recompensa B ya medido](https://github.com/carlosiskindacool/rsys-g10-proyecto/blob/6dbac8ad51ad220fe29710eab7a4c35fd1eb0dc7/reports/sac_b_full_comparison.md) · [Réplicas](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/70).
- **#69.** Integra las comparaciones de recompensa, γ, supervisión y reordenamiento. Identifica qué diferencia permite interpretar cada una y cuáles siguen pendientes. [Síntesis](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/69).
- **#72 y #74.** Coordinas la entrega reproducible y el póster con Carlos. Puedes preparar desde ahora el enlace al código, comandos, versiones, tabla de ejecuciones y limitaciones. Incorpora resultados finales cuando estén congelados y verifica que tanto el documento como el paquete apunten al código. [Entrega](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/72) · [Póster](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/74).

Registra cada hallazgo importante en el hilo lógico con su reporte reproducible. La selección se hace en validación. El bootstrap por usuario y las réplicas entre semillas responden preguntas diferentes.
