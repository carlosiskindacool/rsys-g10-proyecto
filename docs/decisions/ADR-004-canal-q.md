# ADR-004 — Formulación item-level, canal de la señal Q y límites offline

- **Estado:** borrador para revisión del equipo (no decidida)
- **Fecha:** 2026-11-28
- **Propone:** Diego, con la evidencia de F6.4/F6.4.1, F6.5 (#119) y F7.2 (#45)
- **Tarea:** F7.4 ([#47](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/47))
- **Código:** `TransitionLoader` (`src/models/sequential/data.py`), `RewardLoader` (`src/models/sqn/data.py`),
  `DoubleSQN` (`src/models/sqn/model.py`), `SwapStep` y `td_terms` (`src/models/sqn/loss.py`), `SACStep`
  (`src/models/sac/loss.py`)
- **Configuración:** `sequential.sqn` en `config/data.yaml`; recompensas de perfil en `config/reward_*.yaml`

## Contexto

El plan reservó este ADR para responder cómo llega la señal Q a la recomendación. La bitácora del 2026-11-05
dejó la pregunta abierta: con la cabeza Q solo en el codificador compartido, SQN recomienda ítems algo más
populares que SASRec y la recompensa casi no mueve el Top-K. Este documento fija la formulación que implementa
el código, describe el canal por el que Q influye y separa lo observado de lo que los datos offline no permiten
afirmar. No propone un cambio de método: ADR-010 fija el alcance del cierre.

## 1. Formulación (lo que implementa el código)

Es una formulación **item-level** de Xin et al. (2020): cada paso elige un ítem, no una lista.

| Pieza | Definición | Fuente |
|---|---|---|
| Trayectoria | Toda la historia de train de un usuario, sin cortes por sesión | ADR-003 |
| Punto de decisión `t` | Cada descubrimiento (primera escucha) con al menos un evento previo | ADR-002 |
| Estado `s_t` | Los últimos W = 50 eventos antes de `t`, **con** re-escuchas, codificados por SASRec en `h_t` | ADR-002, F5.2 |
| Acción `a_t` | El ítem que el usuario descubrió en `t` (acción **observada** en el log, no elegida por el modelo) | ADR-002 |
| Recompensa `r_t` | B: 1 si descubrió, 2 si además lo re-escuchó dentro de train. Con mitigación: `r_t = B − α · costo_t`, costo en [0,1] según la popularidad del ítem frente a la mediana del perfil de train | ADR-002, ADR-015 |
| Transición | `s_{t+1}` = estado justo antes del siguiente descubrimiento de train (incluye `a_t` y las re-escuchas de entremedio); el último descubrimiento de train es terminal | F6.1, `TransitionLoader` |
| Objetivo TD | `y = r_t + γ · Q_otra(s_{t+1}, a*)`, `a* = argmax_{i no escuchado} Q_aprende(s_{t+1}, i)`; dos redes que se alternan (Double Q) | ADR-008 |
| γ | 0,5 | `sequential.sqn.gamma`, F6.3 |
| Cota de escala | `r_max / (1 − γ)` = 4 con B | F6.4 |

```
historia (W eventos) ──► encoder SASRec compartido ──► h_t ──┬──► cabeza supervisada ──► ranking (top-10)   [CE con a_t]
                                                             └──► cabeza Q ──► Q(s_t, ·)                     [TD con r_t, s_{t+1}]
                              ▲                                                    │
                              └──────── gradiente de L_Q (único canal en SQN) ─────┘
```

## 2. El canal de la señal Q

| Método | Qué genera el ranking | Cómo llega la recompensa al ranking |
|---|---|---|
| SQN (B o con mitigación) | Cabeza supervisada | **Solo indirectamente**: L_Q actualiza el encoder compartido y cambia `h_t`, que la cabeza supervisada usa. Q nunca puntúa ítems para recomendar |
| SAC de Xin | Cabeza supervisada | Además del encoder, Q (con gradiente detenido) pondera la CE de cada ejemplo |
| Control supervisado ponderado (#127) | Cabeza supervisada (SASRec) | Sin Q: la recompensa inmediata pondera la CE de cada ejemplo |

Consecuencia: en SQN, una recompensa solo cambia la recomendación si cambia la representación que comparten
las dos cabezas. Una Q estable o bien escalada no basta por sí sola.

## 3. Evidencia observada

Todas las cifras salen de reportes generados por código, en validación y con una semilla por corrida.

- **Estabilidad sin convergencia demostrada** ([`stability_summary.md`](../../reports/stability_summary.md), #45).
  SQN-B (10.000 usuarios, 20 épocas) no diverge y L_Q baja de 1,01 a 0,44. Q(s,a) medio sube de 2,65 a 3,21 sin
  aplanarse; su p99 queda sobre la cota y el max Q_online(s') medio llega a 1,36 × cota.
- **Peso de Q en el encoder** (mismo reporte). ‖∇L_Q‖/‖∇L_s‖ baja de 1,04 a 0,61 y el coseno entre gradientes es
  negativo en la mayoría de las sondas: Q empuja el encoder, cada vez menos que la CE y en dirección parcialmente
  opuesta.
- **Q llega débil al Top-K** ([`sqn_stability_paper.md`](../../reports/sqn_stability_paper.md), Double Q `swap`).
  Frente a su placebo, B, C, D y E cambian 35–43 % del top-10, menos que dos semillas de SASRec entre sí (58,5 %).
  Solo A, con una recompensa grande, supera ese ruido y pierde calidad.
- **El contenido de B mueve el desajuste más que la calidad** (mismo reporte y #45). Frente a su placebo, B cambia
  %ΔMedian en −7,1 pp (ruido +2,7 pp), mientras que su diferencia de nDCG queda dentro del ruido.
- **SQN-B frente a SASRec** ([`sqn_eval.md`](../../reports/sqn_eval.md)). Con los 115.779 usuarios, SQN-B recomienda
  ítems algo más populares (ARP@10 +303 en val, IC pareado excluye cero).
- **Mitigación a presupuesto completo** ([`f54_full/README.md`](../../reports/f54_full/README.md)). La recortada
  al 15 % mantuvo la calidad y **aumentó** el desajuste frente a SQN-B (55,68 % → 57,09 %).
- **SAC-B** ([`sac_b_full_comparison.md`](../../reports/sac_b_full_comparison.md)). Ponderar la CE con Q no mejoró
  el compromiso calidad–desajuste frente a SQN-B.

No se ejecutaron F7.1 (correlación de Q con la popularidad) ni F7.3 (comparación de representaciones): se
cerraron como *not planned* el 2026-11-23. La hipótesis de que el `max` del objetivo TD favorece ítems populares
sigue **sin verificar**.

## 4. Interpretación y límites offline

**Lo que la evidencia permite decir (asociación, en estas corridas):**

- En SQN la señal de recompensa actúa como un regularizador del encoder compartido más que como un criterio de
  ranking. Su efecto sobre el Top-K es pequeño frente al ruido entre semillas, salvo con recompensas grandes.
- La sobreestimación del `max` persiste con Double Q. Estabilidad de las pérdidas no equivale a convergencia de Q.

**Lo que los datos offline no permiten decir:**

- **Efecto causal de otras listas.** Las acciones `a_t` son escuchas observadas bajo el sistema que el usuario
  tenía (no nuestras recomendaciones). El log no contiene la respuesta del usuario a un top-10 distinto, así que
  Q(s, i) para ítems no observados es una extrapolación del modelo, no una estimación identificada del efecto de
  recomendarlos.
- **Mejora de largo plazo por γ > 0.** γ = 0,5 propaga valor entre descubrimientos del log, pero no demuestra que
  recomendar según Q mejore la trayectoria futura del usuario. La comparación γ = 0 frente a γ = 0,5 (#120) mide
  una diferencia offline en validación, no un efecto de largo plazo.
- **Formulación de listas.** Acción y recompensa son por ítem. Nada aquí justifica SlateQ ni una formulación de
  slate; la lista final la arma el ranking de la cabeza supervisada (y, si se aplica, el re-ranking de F12).
- **La media de la recompensa del log** es la de recompensas fijas de los datos; no mide mejora de política.

**Hipótesis plausibles sobre los datos (no verificadas en este proyecto).** Ambas están documentadas en la
literatura como factores que afectan la eficacia de modelos entrenados con logs; aquí no se midió su incidencia.

1. **Error de extrapolación de Q fuera de los datos.** En aprendizaje por refuerzo offline, los valores Q de
   pares estado-acción poco o nada presentes en el log se estiman mal, y el `max` del objetivo TD los propaga;
   Fujimoto et al. (2019) muestran que por esto DQN y DDPG fallan al aprender de datos que no provienen de su
   propia política. En este proyecto el `max` recorre ~56.000 ítems, la mayoría con pocas acciones observadas, y
   la sobreestimación observada en §3 (max Q_online(s') ≈ 1,36 × cota) es compatible con ese mecanismo. Que
   además favorezca a los ítems populares (mejor estimados por tener más acciones) sigue sin verificar: F7.1 no
   se ejecutó.
2. **Escuchas confundidas por sistemas anteriores.** Las escuchas registradas ya estaban influidas por la
   exposición que daban otras plataformas, por lo que no son una muestra neutral de las preferencias (sesgo de
   selección; Schnabel et al., 2016). Chaney et al. (2018) muestran en simulación que entrenar con datos
   confundidos por recomendaciones previas homogeneiza el comportamiento sin mejorar la utilidad, que la
   homogeneización es mayor para los usuarios con menor utilidad relativa, y que evaluar con datos confundidos
   favorece a los sistemas parecidos al que generó los datos. Esto puede limitar cuánto una recompensa
   aprendida desde el log logra alejar las recomendaciones de lo popular.

## 5. Ablaciones de F10 como comparaciones empíricas

Cada comparación responde una pregunta acotada en validación. Ninguna exige una mejora positiva: un resultado
nulo o negativo es evidencia válida.

| Comparación | Qué difiere | Qué permite observar | Issue |
|---|---|---|---|
| SQN-B vs SQN con mitigación | La recompensa | Efecto del término anti-sesgo con relevancia base comparable | #64 |
| γ = 0 vs γ = 0,5 (misma recompensa) | El bootstrap; γ = 0 conserva la cabeza Q y su TD | Aporte offline del bootstrap | #120 |
| Control ponderado vs SQN con mitigación | Sin Q: la recompensa inmediata pondera la CE | Si priorizar ejemplos basta sin aprender Q | #127 / #121 |
| SQN vs SAC de Xin | Q además pondera la CE | Si usar Q como peso hace más efectiva la señal | #124 / #125 |
| Con y sin el mismo re-ranking | Selección final de la lista | Si entrenamiento y selección se complementan | F12 / #69 |

Estas comparaciones describen diferencias entre configuraciones entrenadas con los mismos datos y presupuesto.
No identifican por sí solas el efecto causal de cada componente: comparten semilla, muestra y decisiones de
selección.

## Decisión propuesta

1. Documentar SQN como formulación item-level con recomendación desde la cabeza supervisada; Q influye solo a
   través del encoder compartido (y, en SAC, como peso de la CE).
2. Reportar los resultados de F10 como comparaciones empíricas offline, sin lenguaje causal ni de largo plazo.
3. No usar Q para puntuar el ranking ni adoptar formulaciones de lista dentro del alcance de ADR-010.

## Pendiente antes de decidir

- Revisión del equipo de la formulación y de los límites.
- Incorporar los resultados de #64, #120, #121 y #125 cuando existan, sin cambiar las preguntas de la tabla.
- Decidir si vale la pena una prueba acotada de la hipótesis Q–popularidad (F7.1 quedó sin ejecutar).

## Referencias

- Chaney, A. J. B., Stewart, B. M., & Engelhardt, B. E. (2018). *How Algorithmic Confounding in Recommendation
  Systems Increases Homogeneity and Decreases Utility.* RecSys '18. [arXiv:1710.11214](https://arxiv.org/abs/1710.11214)
- Fujimoto, S., Meger, D., & Precup, D. (2019). *Off-Policy Deep Reinforcement Learning without Exploration.*
  ICML, PMLR 97:2052–2062. [proceedings](https://proceedings.mlr.press/v97/fujimoto19a.html)
- Schnabel, T., Swaminathan, A., Singh, A., Chandak, N., & Joachims, T. (2016). *Recommendations as Treatments:
  Debiasing Learning and Evaluation.* ICML, PMLR 48:1670–1679. [proceedings](https://proceedings.mlr.press/v48/schnabel16.html)
- Xin, X., Karatzoglou, A., Arapakis, I., & Jose, J. M. (2020). *Self-Supervised Reinforcement Learning for
  Recommender Systems.* SIGIR '20. [arXiv:2006.05779](https://arxiv.org/abs/2006.05779)
