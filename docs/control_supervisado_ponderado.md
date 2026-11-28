# Control supervisado ponderado por recompensa inmediata

Estado: Diego implementó el control en #127. El entrenamiento comparativo corresponde a #121.
Se conserva SASRec como backbone, con la misma entrada secuencial y cabeza de ranking supervisada.
Se usa la recompensa de mitigación seleccionada por #64 tras el piloto de dos candidatas (ADR-014).

## Qué cambia respecto a SASRec

Para cada ejemplo b, calcular CE_b del próximo ítem observado y la recompensa inmediata r_b.
El peso depende solo de r_b y de la transformación acordada, sin aprender un valor futuro:

    w_b = g(r_b) >= 0
    L_control = mean(peso_normalizado_b * CE_b)

#127 debe definir g, normalización y comportamiento cuando todos los pesos son cero; el caso de
rewards negativos debe quedar explícito. La normalización debe recuperar CE base para pesos
positivos constantes. No inventar un desplazamiento/clipping silencioso ni modificar por ello la
recompensa consumida por SQN/SAC. Guardar transformación y parámetros antes de comparar rendimiento.
Alpha=0 recupera B, que distingue descubrimiento/re-escucha; no garantiza pesos constantes ni
identidad con SASRec sin ponderar. La prueba de equivalencia con CE corresponde a pesos constantes.

| Método | Señal de entrenamiento supervisado | Término Q/TD |
|---|---|---|
| SASRec | CE sin ponderar | Ausente |
| Control supervisado | CE ponderada por recompensa inmediata transformada | Ausente |
| SQN | CE sin ponderar | TD entrena Q y encoder compartido |
| SAC de Xin | CE ponderada por Q aprendido con gradiente detenido | TD continúa entrenando Q |

El control pregunta si priorizar ejemplos mediante la señal inmediata alcanza un compromiso
calidad-desajuste parecido sin aprender Q. SQN gamma=0 conserva la cabeza Q y su pérdida TD: es
otro control, no la misma pérdida. Estas comparaciones ayudan a interpretar el mecanismo y no
constituyen por sí solas una identificación causal de cada componente.

## Entrega y evaluación

Diego entrega en #127 pérdida por ejemplo, manejo de signos/casos límite, configuración y comando
probados. Puede implementar la interfaz antes de que #64 fije la candidata final. Diego ejecuta
#121 con una sola candidata/alpha seleccionados y la transformación de pesos congelada. No entrena
el producto de ambas candidatas y todos sus pesos.

Conservar datos, exclusiones y evaluación; documentar presupuesto por red/total y criterio de
checkpoint para que la comparación sea interpretable. Guardar listas y métricas por usuario y usar
la suite final, grupos, quintiles y el mismo re-ranking según disponibilidad. Selección solo en
validation. Un resultado nulo también es evidencia. La implementación se verificó en #127; esta especificación no
reporta una corrida ejecutada.
