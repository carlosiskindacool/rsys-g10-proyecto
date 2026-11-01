# ADR-001 — Encoder secuencial DL: SASRec

- **Estado:** decidida
- **Fecha:** 2026-11-01
- **Decidió:** el equipo (grupo 10)
- **Tarea:** F0.3 ([#11](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/11))
- **Insumo:** [`docs/literature/sequential_baselines.md`](../literature/sequential_baselines.md) (F0.2)

## Contexto

El baseline secuencial (F5) y SQN (F6 en adelante) comparten el encoder: mismo modelo, distinto
entrenamiento. Así, cualquier diferencia entre ambos se puede atribuir a la señal RL y no a la arquitectura.
Los candidatos eran GRU4Rec y SASRec, los dos usados por Xin et al. (2020) como base de SQN.

## Decisión

**Usamos SASRec** (Kang & McAuley, 2018) como encoder del baseline secuencial y de todas las variantes de SQN
del proyecto.

Razones, detalladas en la comparación:

- Está diseñado para historiales por usuario, que es lo que tiene Music4All-Onion, no para sesiones cortas.
- En SQN es una base más fuerte que la GRU: la supera en las 4 comparaciones de NDCG@10 de Xin et al., con y
  sin SQN. Una base fuerte evita confundir "RL ayuda" con "el modelo base era débil".
- Da un estado causal `s_t` en cada posición, que es lo que necesita la cabeza Q.
- Es un baseline bien replicado cuando se entrena con cross-entropy (Klenitskiy & Vasilev, 2023). GRU4Rec
  tiene un historial de reimplementaciones con fallas (Hidasi & Czapp, 2023).

## Lo que esta decisión no fija

Estos puntos venían como recomendación en la comparación. Se fijan en las tareas indicadas, eligiendo con
validation cuando corresponde:

| Punto | Recomendación de la comparación | Dónde se fija |
|---|---|---|
| Esquema de entrenamiento | Estilo SQN: un estado → un siguiente ítem | F5.2 / F5.3 |
| Pérdida | Cross-entropy sobre los 56.512 ítems, idéntica en baseline y SQN; nunca una sola muestra negativa | F5.3 |
| Ventana de contexto | Probar 50 y 200 últimos ítems (SQN usa 10) | F5.2, por validation |
| Muestra de usuarios y hardware | 10–20k usuarios; confirmar quién tiene GPU | F5.2 |
| Uso de sesiones | — | F1.4 (ADR-003) |
| Re-escuchas en entrenamiento y evaluación | — | F1.3 (ADR-002) |

## Consecuencias

- F5.1 (implementar el encoder) queda lista para empezar. Se puede desarrollar con datos sintéticos mientras
  F1.1 construye las secuencias reales.
- Hay que agregar `torch` a `requirements.txt` en F5.1.
- **Riesgo de memoria:** calcular la pérdida en todas las posiciones, como el SASRec original, no cabe con
  cross-entropy completa sobre 56k ítems (~11,6 GB de logits por batch de 256 con L = 200). Por eso el esquema
  de un estado → un siguiente ítem.
- La GRU queda como plan B documentado si SASRec no entrena a tiempo. Cambiar de encoder obliga a reentrenar
  el baseline y SQN juntos.
