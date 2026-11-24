# ADR-014 — Dos candidatas de recompensa y un piloto acotado

Fecha: 2026-11-24. Elias solicita que Diego pruebe más de una recompensa de mitigación.
Se concreta el alcance en dos penalizaciones distintas. Esta decisión sustituye solo la cardinalidad
única de F8 en ADR-010; conserva pregunta, métricas, relevancia B, responsables y dependencias.
Las fórmulas concretas siguen a cargo de Diego en #50: este ADR no las da por implementadas.

## Diseño y justificación

Para j en {1,2}, mantener la base B=(descubrimiento 1, re-escucha 2):

    r_j,alpha(u,i) = r_B(u,i) - alpha * c_j(u,i)

Definir dos c_j distintas con referencia al historial individual de train. Dos alphas o un simple
reescalamiento de la misma función no cuentan como dos candidatas. Antes de entrenar, entregar
fórmula, hipótesis, signo/rango, unidades, normalización y ejemplos contrastados: ítem por encima,
igual o por debajo de la mediana del historial, extremos, unseen y perfil inválido/m_u<=0. Justificar
cualquier asimetría. Explicar el vínculo entre señal por ítem y mediana del Top-10 sin afirmar que
la señal optimiza exactamente la métrica de lista. Popularidad y perfiles siguen fijados con train.

#49 expone candidata y alpha por configuración, reutilizando los loaders existentes. Alpha=0 debe
reproducir B para las dos implementaciones. #56 verifica escala/signos/pérdidas; #57 fija exactamente
dos intensidades positivas por candidata antes de medir rendimiento. El mismo alpha numérico puede
tener efectos distintos entre fórmulas: justificar intensidades y registrar diferencias de escala.
No introducir desplazamientos o recortes silenciosos para SAC o para el control supervisado.

## Piloto de Diego (#54)

| Configuración | Fórmula | Intensidad |
|---|---|---|
| B compartida | B | alpha=0 |
| Candidata 1, intensidad 1 | B-alpha*c1 | Primer alpha positivo fijado |
| Candidata 1, intensidad 2 | B-alpha*c1 | Segundo alpha positivo fijado |
| Candidata 2, intensidad 1 | B-alpha*c2 | Primer alpha positivo fijado |
| Candidata 2, intensidad 2 | B-alpha*c2 | Segundo alpha positivo fijado |

Cinco configuraciones por semilla; piloto inicial con una semilla común. Fijar antes usuarios,
backbone SQN, gamma, batch, actualizaciones por red/total y regla de checkpoint. Guardar el manifiesto,
versiones y rutas separadas. B se comparte solo al verificar identidad de configuración, datos y
presupuesto; no sustituirla por una corrida histórica de otro presupuesto. Conservar fallos y
resultados negativos. No cruzar aquí ambas candidatas con gamma, SAC, re-ranking y réplicas.

Evaluar en validation con magnitud/signo del desajuste, nDCG/Recall, grupos y quintiles. Usar el
criterio de ADR-010: caída relativa de nDCG <=5% frente a SASRec global y en cada grupo; entre
puntos admisibles priorizar menor desajuste. Carlos fija en #64 una candidata, alpha y escala para
las comparaciones posteriores. Si ninguna mitigación mejora, declararlo; B como mejor punto no
constituye mitigación lograda ni motiva ampliar automáticamente la búsqueda.

## Controles posteriores y responsabilidad

La configuración seleccionada se usa en gamma (#120), control supervisado (#127/#121) y comparación
SAC (#125), con sus dependencias vigentes. No repetir todos esos controles por ambas candidatas.
Diego define/implementa y ejecuta el piloto; Carlos selecciona; Elias implementa el control
supervisado y Diego lo entrena. C/#129, A-E históricos y el objetivo composicional/JSD siguen fuera
del alcance activo. No se cambian métricas ni se usa test para seleccionar.

El control es SASRec con CE por ejemplo ponderada por una transformación no negativa y explícita de
la recompensa inmediata seleccionada. Carece de Q, TD y bootstrap. La transformación/normalización
se concreta en #127; no se fija aquí una conversión arbitraria de rewards negativos. Ver
[especificación del control](../control_supervisado_ponderado.md). No equivale a SQN con gamma=0.

Este ADR y el ajuste del plan/handoffs documentan alcance; no son implementación ni corridas nuevas.
