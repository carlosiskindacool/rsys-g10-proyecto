# Exploración preliminar de recompensas para SQN-Bias

Fecha: 2026-11-25. Avance parcial autorizado de #50; Diego mantiene la responsabilidad de la
integración, Elias contribuye a esta exploración. Continúa ADR-010/014 y no cierra #49/#50/#56/#57.
Las fórmulas siguientes son propuestas de adaptación al proyecto, no resultados demostrados ni
fórmulas atribuidas literalmente a los papers. No se entrenaron modelos ni se evaluó validation/test.

## Fundamento y fuentes primarias

- [Lesota et al. (2021), Analyzing Item Popularity Bias of Music Recommender Systems](https://arxiv.org/pdf/2108.06973),
  sección 3: compara popularidad de recomendaciones e historial individual, incluyendo cambios
  relativos de mediana. Motiva nuestra referencia histórica; nuestro Top-10 y estadísticas fijadas
  con train siguen ADR-010 y no constituyen una réplica de todo su protocolo.
- [Abdollahpouri et al. (2021), User-centered Evaluation of Popularity Bias in Recommender Systems](https://arxiv.org/abs/2103.06364):
  distingue usuarios con diferentes preferencias por popularidad y cuestiona evaluar mitigación
  solo por reducir concentración global. Respalda conservar historial y grupos; no incorporamos
  su métrica o algoritmo como recompensa ni reabrimos JSD/composición.
- [Xin et al. (2020), Self-Supervised Reinforcement Learning for Recommender Systems](https://arxiv.org/pdf/2006.05779),
  secciones 3.1/3.2: la recompensa guía el crítico compartido con el recomendador; SAC usa Q como
  peso supervisado. Esto explica el canal de integración, sin demostrar que nuestras penalizaciones
  reduzcan sesgo. Las adaptaciones locales y el tratamiento de Q se conservan según ADR-012.

## Notación y objetivo

P(i) es la popularidad por reproducciones de train ya guardada por F1.6; m_u es la mediana de
P de los ítems distintos del historial de train del usuario. Se reutilizan esos archivos sin
reconstruir perfiles, popularidad, grupos ni splits. B vale 1 si el descubrimiento no tuvo re-escucha
y 2 si la tuvo dentro de train, según el protocolo actual.

La métrica final sigue siendo mediana_u(|delta_u|), con:

    delta_u = 100 * (median(P(Top10_u)) - m_u) / m_u

Buscamos una señal local por acción que favorezca ese objetivo manteniendo relevancia:

    r_j,alpha(u,i) = B(u,i) - alpha * c_j(u,i)

Cada señal trata desvíos hacia arriba y hacia abajo. Un mismo ítem puede encajar con el historial
mainstream y estar muy por encima de un perfil niche; el premio no depende solo de ser cola larga.
Las dos candidatas no introducen objetivos nuevos ni prometen optimizar exactamente la lista.

La referencia es el historial observado, que también refleja exposición previa. Acercarse a él
mide calibración de popularidad histórica: no identifica por sí solo las preferencias sin sesgo
ni demuestra eliminar causalmente el sesgo de exposición. La mediana resume solo parte de la
distribución; calidad y cortes por grupos siguen siendo necesarios para interpretar los resultados.

## Candidata 1: desviación relativa recortada

    c1(u,i) = min(abs(P(i)/m_u - 1), 1)       para m_u>0

Interpreta distancia porcentual respecto al historial. Una popularidad 50% mayor o menor recibe el
mismo costo; un ítem al doble alcanza el costo máximo. Es fácil relacionarla con el delta relativo
de evaluación. Hipótesis: reducir el peso de descubrimientos que alejan mucho el perfil podría
mover la mediana de las recomendaciones hacia el historial.

Límite: por encima del doble todas las popularidades reciben el mismo costo; pierde información
sobre la gravedad de extremos superiores. También empuja ítems individuales al centro, un requisito
más fuerte que el desajuste de mediana de una lista. Puede perjudicar elecciones legítimas alejadas
del centro de un historial diverso.

## Candidata 2: distancia simétrica entre popularidades

    c2(u,i) = abs(P(i)-m_u) / (P(i)+m_u)     para m_u>0

Está acotada y trata igual alejarse por un factor k hacia arriba o por su recíproco hacia abajo.
Por ejemplo, doble/mitad tienen el mismo costo; para popularidades positivas equivale a
`tanh(abs(log(P(i)/m_u))/2)`. La identidad describe la simetría, no introduce una transformación
logarítmica de los datos de evaluación ni un hiperparámetro adicional.

Hipótesis: medir factores de popularidad resulta menos sensible a la escala de los extremos y
puede equilibrar la corrección de sobre- y subpopularidad. Mantiene diferencias entre extremos
sin un corte duro en el doble. Límite: la simetría multiplicativa no es exactamente la métrica
porcentual del proyecto; puede privilegiar un compromiso distinto y no tiene garantía de mejorarla.

Ambas cambian prioridades: para un historial de mediana 100, las popularidades 50 y 150 empatan
en c1, pero no en c2. Las popularidades 50 y 200 empatan en c2, pero no en c1. Esto no se obtiene
solo cambiando alpha. Los números y otros ejemplos salen del [reporte generado](../../reports/reward_candidates_exploration.md).

## Escala, B y compatibilidad con los controles

c1 y c2 están en [0,1], pero c1>=c2 para cualquier entrada válida. Por tanto, usar el mismo alpha
aplica un castigo sistemáticamente más fuerte con c1. Igualar rangos por sí solo no iguala efectos.
Como sondeo, el reporte compara una atenuación relativa media común calculada solo con train:

    eta = mean_train((B-r)/B)
    alpha_j = eta / mean_train(c_j/B)

Los valores eta=5%/15% del archivo `config/reward_candidates_exploration.yaml` son ilustraciones de
factibilidad, no pesos elegidos por rendimiento. La escala final de #56/#57 debe fijarse con la
muestra/presupuesto que se empleen en el piloto. Igualar esa media no iguala la varianza ni los
efectos por grupo; el CSV de grupos también separa B=1 y B=2. Restar el mismo costo absoluto afecta
más en términos relativos a B=1 que a B=2, aun conservando su diferencia base.

Si 0<=alpha<1, las recompensas quedan en [1-alpha,2]. Es una zona inicial fácil de interpretar y
no requiere ocultar recortes de rewards negativos. El reporte indica la factibilidad sin forzarla.
La recompensa multiplicativa B*(1-alpha*c) sería otra decisión de combinación; no se cruza ahora
como un factor adicional con las dos formas. Si después se estudia, deberá distinguirse su efecto
del de la penalización elegida.

Para el control supervisado, una posibilidad en esta zona positiva es g(r)=r con normalización
explícita de pesos; #127 debe fijar su definición y los casos cero/negativos. Para SAC, conservar Q
crudo: recompensas positivas no impiden que el crítico estimado produzca Q negativos, como ya
ocurrió con B. No proponer offsets o clipping automáticos para que la corrida parezca estable.

## Casos límite y diferencia con el re-ranking

- m_u<=0/no finito: fallback c=0 y recuperar B; contabilizar estos ejemplos aparte. La evaluación de
  desajuste ya tiene reglas de elegibilidad; no usar un epsilon para fingir un perfil válido.
- P(i)=0 y m_u>0: ambas dan costo máximo. Un ítem unseen no tiene positivos de entrenamiento por
  definición; esta señal no resuelve por sí sola su falta de evidencia.
- P(i)=m_u: costo cero y reward B. Alpha=0: recuperar B exactamente para toda entrada admisible.
- La mediana de lista puede coincidir con m_u aunque muchos ítems estén lejos. El reporte genera
  un contraejemplo de diez canciones con mediana correcta y penalización individual alta. Esto
  impide afirmar que minimizar los costos individuales equivale a minimizar |delta_u|.

El re-ranking de #123 calcula directamente el desajuste de cada lista dentro de su pool. Estas
recompensas actúan antes, durante el entrenamiento, y buscan orientar el modelo; el contraste
entre ambos mecanismos y su combinación conserva el hilo original de investigación.

## Alternativas consideradas para contextualizar, fuera del primer piloto

| Alternativa | Motivo para no priorizarla ahora |
|---|---|
| Bonus de rareza global, inverso de P(i) | Premia cola larga sin considerar el perfil; puede sobrecorregir usuarios mainstream. |
| Penalizar solo P(i)>m_u | Corrige una dirección pero deja gratis alejarse por debajo; nuestra métrica penaliza ambas direcciones. |
| Banda de tolerancia basada en dispersión del historial | Puede preservar preferencias diversas, pero requiere nuevas estadísticas/rangos y justificación con la capa de datos. |
| Reward por mejora de la mediana de una lista parcial | Tiene vínculo directo con la lista, pero requiere contexto de selección de slate que no existe en las transiciones SQN actuales; no confundir historia observada con una lista generada. El re-ranking ya ofrece ese contraste. |

Estas alternativas no amplían el piloto de ADR-014 ni reabren las tareas históricas descartadas.

## Diagnóstico reproducible realizado y próximo paso

El [reporte descriptivo](../../reports/reward_candidates_exploration.md) conserva código/configuración,
CSV de costos, ejemplos, calibración y grupos, contraejemplos de mediana, figura y JSON de procedencia.
Muestrea usuarios por los grupos de train existentes y usa todas sus decisiones de descubrimiento
con contexto. Las re-escuchas se obtienen de counts dentro de train; el primer ítem sin contexto se
excluye usando el primer evento de la secuencia y se verifica contra las fronteras persistidas.
No se cargan métricas o listas de validation/test ni se reconstruye la capa de datos.

La implementación de producción es pequeña: RewardLoader puede obtener el usuario mediante
`store.users[self.rows[sel]]` y el ítem desde `batch['target']`; no hace falta cambiar el encoder o
suponer que el batch ya contiene user_idx. Consultar los lookups de P/m, calcular el costo y
modificar únicamente `batch['reward']`, persistiendo candidata/alpha/escala. Esta exploración solo
implementa funciones analíticas y su sondeo; #49 todavía debe integrar el contrato y sus pruebas.

Recomendación preliminar: llevar c1 y c2 a revisión/integración de #50, verificar escala con #56/#57
y ejecutar las cinco configuraciones de #54 con el mismo protocolo. Carlos selecciona una en #64
según calidad y desajuste global/por grupos; no elegir por menor costo de train. No se cambia la
RQ, no se anuncia mitigación lograda y no se inicia otra corrida SAC o SQN completa por este sondeo.

Actualización 2026-11-26: [ADR-015](../decisions/ADR-015-recompensa-por-cancion.md) documenta la integración posterior y los comandos de entrenamiento. Este sondeo se conserva como evidencia de escala previa al piloto.
