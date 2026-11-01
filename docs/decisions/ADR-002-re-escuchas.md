# ADR-002 — Re-escuchas: contexto sí, objetivo y evaluación solo de descubrimiento

- **Estado:** decidida (el equipo puede revisarla)
- **Fecha:** 2026-11-01
- **Decidió:** Elias Ayaach, a partir de la recomendación de la sesión de planificación
- **Tarea:** F1.3 ([#15](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/15))

## Contexto

~80% de los eventos de Music4All-Onion son re-escuchas: 252.984.396 eventos sobre 50.016.042 pares
usuario-track distintos. En H1 los tres baselines se evaluaron con `exclude_seen=True`, es decir, solo
descubrimiento. Para el modelo secuencial y SQN hay que decidir qué papel juegan las re-escuchas en el
entrenamiento, en la evaluación y en la recompensa.

## Decisión

| Pieza | Regla |
|---|---|
| **Contexto** (estado `s_t`) | La secuencia real del usuario, **con** re-escuchas. |
| **Objetivo / acción** `a_t` | Solo la **primera escucha** de un ítem por ese usuario. Las re-escuchas no son objetivos. |
| **Recomendación** | Nunca incluye ítems que el usuario ya escuchó. |
| **Evaluación** | **Discovery**, igual que H1: acierto = un ítem que el usuario escucha por primera vez en test. |
| **Recompensa de relevancia** | Las re-escuchas se usan como señal de preferencia: "descubrió el ítem" frente a "lo descubrió y lo volvió a escuchar", análoga a click/compra en SQN. |

Ejemplo: en la secuencia `A B A A C B D` hay tres transiciones, una por descubrimiento: `[A] → B`,
`[A B A A] → C` y `[A B A A C B] → D`. Las re-escuchas de A y B forman parte de los estados, pero nunca son la
acción.

## Por qué

- **Responde la pregunta de investigación.** El sesgo de popularidad importa en lo que se le propone al
  usuario descubrir. Recomendarle lo que ya escucha es trivial.
- **Conserva lo construido.** nDCG, Recall, ARP y %ΔMedian se calculan igual que en H1. APLT, Coverage y Gini
  (F4) se calculan sobre las mismas listas de ítems nuevos. Los baselines y los modelos secuenciales quedan
  bajo el mismo protocolo.
- **Evita métricas engañosas.** Si las re-escuchas contaran como acierto, el nDCG se inflaría y %ΔMedian se
  acercaría a 0 por construcción: recomendar el historial reproduce la popularidad del historial.
- **Alinea entrenamiento y evaluación**, y reduce los objetivos de ~253M a ~50M.
- **Da una recompensa graduada** a un dataset que no distingue click de compra.

## Consecuencias por tarea

| Tarea | Qué exige esta decisión |
|---|---|
| F1.1 secuencias | Guardar **todos** los eventos, re-escuchas incluidas, con una columna `is_first_listen`. Así la decisión se puede cambiar sin rehacer el barrido de 253M eventos. |
| F3.3 baselines temporales | Test = ítems escuchados por primera vez en la ventana de test. `exclude_seen=True` como en H1. |
| F5.3 baseline secuencial | Cross-entropy solo en los puntos de decisión (primeras escuchas), ocultando del softmax los ítems ya escuchados. |
| F6.1 transiciones | Una transición por primera escucha. Las re-escuchas intermedias entran en `s_{t+1}`. |
| F6.2 Q-head | El `max` del objetivo TD se toma solo sobre ítems que el usuario no ha escuchado en `s_{t+1}`. Es el único cambio respecto de Xin et al. (2020), que toman el máximo sobre todo el catálogo. |
| F6.3 SQN base | Recompensa de relevancia binaria (descubrió / descubrió y re-escuchó). Los valores exactos se fijan ahí; SQN original usa una razón 5:1 entre compra y click. |
| F8.5 recompensa de preferencia | Estudia variantes graduadas, como `log(1 + re-escuchas)`, frente a la binaria del SQN base. |
| F5.2 ventana de contexto | Se mide en eventos: como el 80% son re-escuchas, 50 eventos pueden contener solo ~10 ítems distintos. |

**Riesgo de fuga de información:** las re-escuchas que alimentan la recompensa se cuentan desde el archivo de
eventos y **solo dentro de la ventana de train**. El archivo de counts suma toda la historia, incluido test, y
no debe usarse para eso.

**Popularidad:** `P(i)` sigue siendo la suma de todas las reproducciones en train, re-escuchas incluidas
(definición de Lesota et al., sin cambios).

## Limitaciones

- El modelo no aprende a predecir repeticiones. Va como limitación en el paper: estudiamos descubrimiento, no
  consumo repetido.
- La limitación conocida de SQN, que solo aprende de acciones observadas (siempre positivas), no cambia. La
  revisa F7.
