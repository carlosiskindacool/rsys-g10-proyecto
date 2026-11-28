# Exploración preliminar de dos recompensas

Generado por src.report.reward_candidates_explore. Solo diagnóstico descriptivo con train; sin entrenamientos ni selección con validation/test.

## Definiciones propuestas

P es popularidad por reproducciones de train; m es mediana individual existente de train. B=1/2 según re-escucha dentro de train.

    c1 = min(abs(P/m - 1), 1)
    c2 = abs(P-m)/(P+m)
    r = B - alpha*c

Ambas usan m>0. Perfil inválido: c=0, recuperar B y contabilizar el caso aparte. P=0 con m>0 produce c=1. No se usan epsilon, recortes de reward o cambios de B implícitos.

## Casos sintéticos (m=100)

| P_over_m | P_example_m100 | relative_clipped | symmetric_ratio |
|---|---|---|---|
| 0.0000 | 0.0000 | 1.0000 | 1.0000 |
| 0.2500 | 25.0000 | 0.7500 | 0.6000 |
| 0.5000 | 50.0000 | 0.5000 | 0.3333 |
| 1.0000 | 100.0000 | 0.0000 | 0.0000 |
| 1.5000 | 150.0000 | 0.5000 | 0.2000 |
| 2.0000 | 200.0000 | 1.0000 | 0.3333 |
| 4.0000 | 400.0000 | 1.0000 | 0.6000 |
| 10.0000 | 1000.0000 | 1.0000 | 0.8182 |

Son popularidades de ejemplo; no son resultados de recomendación. c1 interpreta porcentajes respecto al historial y satura al duplicarlo. c2 es simétrica al intercambiar P y m y trata igual un factor 2 o 1/2; cambia la prioridad relativa de ejemplos, no es un reescalamiento constante de c1.

## Diagnóstico de train

Muestra de 300 usuarios por grupo fijo, 900 usuarios y 310444 decisiones de descubrimiento con contexto; seed=42. Se excluyó exactamente el primer ítem sin contexto por usuario. No se recalcularon popularidad, perfiles ni grupos.

Las distribuciones por decisión reflejan el muestreo de descubrimientos; la columna por usuario equilibrado da el mismo peso a cada usuario. La muestra sirve para revisar escala y no es una réplica ni una evaluación de mejora.

| candidate | group | users | decisions | mean_cost_per_decision | mean_cost_user_balanced | p50 | p95 | cost_at_ceiling_fraction | mean_cost_over_B |
|---|---|---|---|---|---|---|---|---|---|
| relative_clipped | all | 900 | 310444 | 0.6168 | 0.5957 | 0.6441 | 1.0000 | 0.2634 | 0.4577 |
| relative_clipped | niche | 300 | 125789 | 0.6253 | 0.5965 | 0.6601 | 1.0000 | 0.2672 | 0.4654 |
| relative_clipped | middle | 300 | 127396 | 0.6139 | 0.5973 | 0.6368 | 1.0000 | 0.2649 | 0.4546 |
| relative_clipped | mainstream | 300 | 57259 | 0.6049 | 0.5933 | 0.6244 | 1.0000 | 0.2518 | 0.4475 |
| symmetric_ratio | all | 900 | 310444 | 0.3790 | 0.3623 | 0.3543 | 0.8100 | 0.0000 | 0.2826 |
| symmetric_ratio | niche | 300 | 125789 | 0.3920 | 0.3708 | 0.3645 | 0.8385 | 0.0000 | 0.2927 |
| symmetric_ratio | middle | 300 | 127396 | 0.3748 | 0.3624 | 0.3519 | 0.7938 | 0.0000 | 0.2792 |
| symmetric_ratio | mainstream | 300 | 57259 | 0.3596 | 0.3536 | 0.3384 | 0.7682 | 0.0000 | 0.2681 |

## Calibración ilustrativa, no alphas seleccionados

Para comparar forma con una atenuación media relativa común eta, usar alpha_j=eta/mean_train(c_j/B). Los valores eta de config/reward_candidates_exploration.yaml son ejemplos de factibilidad, no una configuración aprobada para el piloto. Debe repetirse/fijarse #56/#57 sobre la muestra de entrenamiento que se vaya a usar.

| candidate | target_mean_relative_attenuation | illustrative_alpha | positive_envelope_alpha_lt_1 | theoretical_min_B_minus_alpha | observed_min_reward | observed_mean_reward | observed_p05_reward | nonpositive_reward_fraction | actual_mean_relative_attenuation |
|---|---|---|---|---|---|---|---|---|---|
| relative_clipped | 0.0500 | 0.1092 | True | 0.8908 | 0.8908 | 1.4414 | 0.8908 | 0.0000 | 0.0500 |
| relative_clipped | 0.1500 | 0.3277 | True | 0.6723 | 0.6723 | 1.3067 | 0.6723 | 0.0000 | 0.1500 |
| symmetric_ratio | 0.0500 | 0.1769 | True | 0.8231 | 0.8232 | 1.4418 | 0.8710 | 0.0000 | 0.0500 |
| symmetric_ratio | 0.1500 | 0.5307 | True | 0.4693 | 0.4697 | 1.3077 | 0.6129 | 0.0000 | 0.1500 |

c1>=c2 para todas las popularidades válidas; usar el mismo alpha penaliza sistemáticamente más con c1. Igualar la atenuación media no iguala varianza, grupos ni clases B; esas diferencias se conservan en el CSV groups. La penalización aditiva supone una mayor atenuación relativa para B=1 que para B=2 a igual costo.

Si alpha<1, el reward teórico queda en [1-alpha,2]. La columna de factibilidad informa si se cumple; no se fuerza con clipping. Rewards positivos no garantizan Q estimados positivos en SAC.

## Contraejemplo: señal por ítem frente a objetivo de lista

| example | list_popularities | absolute_list_delta_percent | relative_clipped_mean_cost | symmetric_ratio_mean_cost |
|---|---|---|---|---|
| centered | [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0] | 0.0000 | 0.0000 | 0.0000 |
| balanced_extremes | [10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 1000.0, 1000.0, 1000.0, 1000.0] | 0.0000 | 0.7600 | 0.6545 |
| near_center | [90.0, 90.0, 90.0, 90.0, 90.0, 110.0, 110.0, 110.0, 110.0, 110.0] | 0.0000 | 0.1000 | 0.0501 |

Cada lista representa diez canciones distintas con esas popularidades. Las tres tienen la misma mediana y delta de lista cero, pero costos distintos. Ambas señales favorecen cercanía individual al centro y pueden reducir variedad legítima; no optimizan exactamente la mediana. El re-ranking acordado sí evalúa el desajuste de la lista dentro de su pool.

![Diagnóstico](figures/reward_candidates_exploration.png)

## Alcance

Las fórmulas son propuestas de adaptación para el proyecto, no resultados demostrados ni fórmulas atribuidas a los papers. Recomendaciones, fuentes, alternativas y contrato de integración: [investigación](../docs/research/recompensas_preliminar.md). #49/#50 siguen pendientes de integración productiva; #54 no se ejecutó.

Reproducción: .venv/bin/python -m src.report.reward_candidates_explore
