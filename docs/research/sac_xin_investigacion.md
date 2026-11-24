# Investigación para integrar SAC de Xin (#124)

Fecha: 2026-11-24. Estado actualizado: implementación y dry runs verificados; ver [guía operativa](../sac_xin.md).
Este documento conserva el diseño previo y sus fuentes; la comparación experimental sigue pendiente en #125.
Continúa [ADR-010](../decisions/ADR-010-reenfoque-cierre.md) y
[ADR-011](../decisions/ADR-011-implementaciones-handoff.md).
La pregunta y las métricas del proyecto se conservan. B=(1,2) sigue siendo la referencia;
C/#129 está descartada. La comparación experimental pertenece a #125, de Carlos.

## Resultado de la consulta de fuentes

El [paper de Xin et al.](https://arxiv.org/pdf/2006.05779), sección 3.2, ecuación 9,
pondera CE por Q y detiene el gradiente del peso. La figura 1c (página PDF 3) mantiene
actualizaciones TD. Sin embargo, el algoritmo 2 (página PDF 6, líneas 14/23) escribe
L_A + L_s. La diferencia se comprobó visualmente: no es un error de extracción.
El texto propone una fase inicial SQN antes de activar la ponderación.

Se logró consultar el [ZIP oficial RL4REC](https://drive.google.com/file/d/1nLL3_knhj_RbaP_IepBLkwaT6zNIeD5z/view),
enlazado desde [la página del autor](https://xinxin-me.github.io/).
En RC15/SASRec_AC.py y Kaggle/SASRec_AC.py, líneas 101-112, la segunda pérdida suma
CE ponderada por Q detenido y TD; no añade otra CE sin ponderar. Ambos cambian de fase
con 30.000 actualizaciones globales (líneas 246 y 248). GRU difiere: Kaggle usa 15.000;
RC15 activa la ponderación desde el inicio. Son scripts con configuraciones diferentes,
no una receta universal. El código SASRec usa dos optimizadores Adam, uno por fase.

**Conclusión:** implementar CE ponderada + TD resuelve la ambigüedad con apoyo del código
oficial y cumple ADR-010. No es necesario mantener al crítico congelado ni inventar otra
suma de pérdidas. No se afirma que el pseudocódigo contenga una errata confirmada por sus autores.

Los seis archivos consultados están identificados por ruta interna, SHA256 y CRC en
[sac_xin_fuentes.json](sac_xin_fuentes.json). Se extrajeron por rangos HTTP, verificando CRC,
sin ejecutar código externo ni descargar los datasets del ZIP. El archivo contiene unos
913 MB; la consulta selectiva transfirió unos 75 KB. No se incorpora código ajeno al repo.

Como contraste adicional, [SAC.py de Labarca-Silva et al.](https://github.com/alfa-labarca/RL-Proxy-Models/blob/939883a402d7e9671a04910ffe7022db1f9f8b38/RL%20approaches/SAC.py#L228-L239)
también conserva TD y el peso detenido. Es código de un trabajo posterior, no el oficial de Xin.

## Formulación propuesta para nuestro protocolo

Usar las mismas transiciones y exclusiones que SQN, sin modificar la capa de datos. Para cada
ejemplo b de un minibatch, sean CE_b la pérdida next-item y q_b el valor aprendido de su acción:

```text
y_b = r_b + gamma * (1-done_b) * Q_otra(s'_b, argmax Q_aprende(s'_b, i))
L_TD = mean((q_b - stopgrad(y_b))²)

fase inicial:    L = mean(CE_b) + L_TD
fase ponderada: L = mean(stopgrad(q_b) * CE_b) + L_TD
```

La maximización mantiene las exclusiones actuales. CE y q de la acción deben salir de la misma
pasada del encoder; ejecutar dos forward introduciría máscaras de dropout diferentes. Ponderar
antes de promediar: multiplicar media(Q) por media(CE) elimina la asociación por ejemplo.

El actor envía gradientes a la cabeza supervisada y al encoder compartido. El término TD sigue
actualizando Q y el encoder. Detener el gradiente de q en el peso no congela el crítico. La otra
red del Double Q no recibe gradientes en ese paso. La inferencia conserva la cabeza supervisada
de la red a; Q no selecciona directamente el Top-10.

El [contrato de TRFL](https://github.com/google-deepmind/trfl/blob/master/docs/trfl.md#double_qlearningq_tm1-a_tm1-r_t-pcont_t-q_t_value-q_t_selector-namedoubleqlearning)
define TD con medio error cuadrático; nuestro SQN usa MSE completa. Propuesta: mantener la MSE
vigente en SQN y SAC, para aislar la ponderación, y declarar esta adaptación. No cambiar ese
coeficiente junto con la recompensa ni tratar las pérdidas numéricas como idénticas a las de TF.

## Qué reutilizar y dónde integrar

Mapa que guió la implementación, ahora disponible en #124. El estado y los comandos finales están en [la guía operativa](../sac_xin.md).

| Componente | Integración acotada |
|---|---|
| `src/models/sqn/model.py` | Reutilizar SQN/DoubleSQN, `heads()` y forward supervisado. No requiere otro encoder ni otra cabeza. |
| `src/models/sqn/loss.py` | Extraer términos comunes sin cambiar el resultado de SQN. Exponer CE por ejemplo y q_sa con grafo para formar el peso con detach. El aux actual guarda q_sa ya detenido. |
| `src/models/sac/loss.py` (nuevo) | Paso SAC con contador global, moneda reproducible y pérdidas por fase. Reutilizar el cálculo TD y la política de alternancia de SwapStep. |
| `src/models/sac/recommender.py` (nuevo) | Extender SQNRecommender; conservar RewardLoader, evaluación e inferencia. Identidad SAC propia en config/artefactos. |
| `src/models/sac/train.py`, `config/sac.yaml` (nuevos) | CLI pequeña de entrenamiento/recarga, misma interfaz que GRU-CE; configurar T, signo/escala y modo del optimizador. |
| `src/models/sqn/monitor.py` o monitor SAC | Reutilizar TD/Q/gradientes y añadir nombres explícitos para CE cruda, actor ponderado, pesos y fase. No llamar CE cruda al primer término después del cambio. |
| `src/models/sequential/train.py` | Reutilizar Adam y bucle; añadir solo lo necesario para registrar fases y evitar seleccionar un checkpoint que nunca llegó a SAC. Mantener comportamiento anterior por defecto. |
| `src/rerank/adapter.py`, suite final | Usar el contrato de logits supervisados existente. Verificar recarga y candidatos; no reimplementar métricas ni optimizador de listas. |

SQN de referencia debe seguir produciendo las mismas pérdidas e inferencia después del refactor.
No reutilizar los directorios B existentes como destino del entrenamiento SAC.

## Decisiones prácticas antes de la primera corrida

1. **T cuenta actualizaciones globales.** Propuesta `warmup_updates=N`: las primeras N llamadas
   usan SQN y la N+1 activa SAC; N=0 lo activa inmediatamente. No reiniciar al cambiar época ni
   contar por separado cada red. Registrar actualizaciones reales de a/b. Los 30.000 pasos de
   los scripts SASRec son una referencia de procedencia, no un valor que debamos copiar: verificar
   cuántos pasos caben en nuestro presupuesto y fijar un único T antes del piloto comparativo.
2. **Pesos Q sin transformación al verificar la fórmula.** Registrar modo `raw`, sin normalización,
   recorte ni suma de una constante implícitos. Q lineal puede ser negativa incluso con B positiva.
   Un peso negativo invierte el gradiente de ese ejemplo; pesos grandes cambian la relación actor/TD.
   Medir fracción negativa, min/media/p99/max y magnitudes de pérdidas/gradientes. Si no es estable,
   documentar el fallo antes de proponer una transformación; relu/normalizar define una adaptación.
3. **Optimización entre fases.** Recomendación de integración: conservar un Adam y su estado para
   mantener la continuidad del SQN actual; registrar `optimizer_transition=preserve`. Los scripts
   oficiales SASRec tienen Adam separados por fase. No afirmar réplica exacta; no abrir una grilla
   de resets. Si se decide replicarlos, cambiar y registrar esta elección antes de comparar.
4. **Selección y parada.** El trainer actual guarda el mejor nDCG de cualquier época. Para SAC,
   podría devolver una época de warm-up o detenerse antes de la transición. Exigir evidencia de
   actualizaciones ponderadas y seleccionar un checkpoint posterior al cambio, guardando aparte
   el estado al terminar warm-up. Definir una ventana de selección comparable para el control SQN,
   y una paciencia que permita entrar en fase ponderada. Un mejor checkpoint solo de warm-up no
   cuenta como resultado SAC. Si el presupuesto no alcanza, la corrida queda incompleta.
5. **Persistencia.** Guardar T configurado, paso global real, fase del checkpoint, pérdidas, seed,
   tratamiento de Q, coeficiente TD y elección de optimizador. Cargar pesos para inferencia no es
   reanudar entrenamiento: hoy no se persisten todos los estados Adam/RNG/contador. No anunciar
   resume exacto sin implementarlos. Basta una corrida continua para el primer smoke.

Estas son recomendaciones para implementar #124; aún no son hiperparámetros seleccionados ni
resultados de SAC. El detalle de T/ventana/estabilidad se cierra con un piloto acotado en validation.

## Coordinación con la señal anti-sesgo

Podemos implementar y verificar SAC ahora con B positiva, mientras Diego trabaja en #49/#50.
Después conectar la misma recompensa elegida para SQN-Bias: no diseñar una mitigación distinta
para SAC. La implementación inicial no espera a elegir el alpha definitivo.

Para r_alpha = r_B - alpha*c(u,i), Diego debe compartir rango/signo de c y de r_alpha. Si genera
rewards negativos, el significado de ponderar CE directamente con Q requiere revisión explícita.
Desplazar la recompensa para evitar negativos también cambia el entrenamiento y no se debe hacer
en silencio. No hay garantía de que rewards positivos produzcan todos los Q estimados positivos.

SAC amplía el canal por el que una señal aprendida afecta al actor; **por sí solo no introduce
mitigación**. Solo llamarlo SAC-Bias cuando incorpore la señal acordada. Tampoco optimiza exactamente
la mediana del Top-10. Las conclusiones requieren nuestras listas, métricas, grupos y réplicas.

## Verificación y orden de implementación

1. Refactor mínimo de términos SQN y pérdida SAC pura. Probar ponderación por ejemplo con Q y CE
   no constantes; pesos uno reproducen CE, cero anulan el actor y un peso negativo tiene el signo
   previsto. Comprobar actor sin gradiente en q_head, TD con gradiente no nulo en q_head y otra red
   sin gradiente. Repetirlo después del warm-up, para demostrar que el crítico sigue aprendiendo.
2. Paso/contador y adaptador. Probar N=0/1/2, cruce entre épocas, moneda reproducible, restauración
   de modo train/eval, inferencia supervisada y persistencia. Mantener la regresión de SQN.
3. Smoke real breve con B y T pequeño, cruzando ambas fases. Guardar logs/contadores y checkpoint
   seleccionado en fase SAC; recargarlo y obtener las mismas listas/candidatos. CPU primero y prueba
   pequeña en MPS/CUDA disponible. Una corrida corta valida ejecución, no superioridad.
4. Entregar a Carlos configuración/comando/artefactos y evidencia para #125. Congelar presupuesto,
   T y regla de selección antes de comparar SQN/SAC con misma recompensa, gamma, muestras y semillas.
   Comparar primero B para verificar el mecanismo; la comparación de mitigación usa la recompensa
   acordada con Diego. Coordinar esta etapa con #64 y #123 según las dependencias de #125.

No ejecutar un factorial de T, alpha, gamma y lambda. El control CE ponderada por recompensa de
#127 usa una señal inmediata; SAC usa Q aprendido y TD. Gamma=0 cambia el bootstrap de SQN/SAC,
pero conserva el encoder secuencial y no los convierte en el mismo control supervisado.

**Actualización de cierre de #124:** código, configuración, pruebas de gradientes/transición y dry runs reales con recarga/inferencia ya verificados. La guía y ADR-012 registran las decisiones finales. Falta la comparación experimental #125; los dry runs no la completan.
