# Registro de uso de IA (Claude) de Diego Lizama

Informe Midterm, grupo 10. Este registro corresponde **solo al uso que hizo Diego Lizama** de Claude (modo
Cowork de la app de escritorio, modelo Claude Opus 5.5, Anthropic) entre el 1 y el 6 de noviembre de 2026.
Cubre el track C: F4.1 a F4.4 (suite de métricas) y F0.1 (trabajos relacionados). Respalda el Anexo D del
informe, junto con los registros de los demás integrantes.

## Decisiones tomadas en esta conversación

Las decisiones de fondo las tomó Diego. Abajo van con sus mensajes textuales y lo que salió de cada una.

| Decisión | Mensaje del usuario | Resultado |
|---|---|---|
| Partir con el track C | "a mi me toca el track C. Que hay hecho actualmente de este?" y "son estas seccioness. Me gustaría empezar desde ya" | Implementación de F4.1 (APLT) y F4.2 (Coverage y Gini) con tests |
| Seguir la definición de la issue | "hazlo solo con tail y commitealo" | APLT cuenta como cola larga solo `tail`. Se revirtió la propuesta de incluir `unseen` |
| Revisar antes de mergear | "revisalo una vez más antes de hacer el merge" | Se detectó y corrigió un error: el reporte de exposición mezclaba corridas de entrenamiento (muestras de 5.000 usuarios) con evaluaciones completas |
| Mantener la notación de la Entrega 1 | "la notación coincide con la utilizada en la entrega 1? Esto debido a que utilizamos formulas especificas para las metricas dentro de la entrega 1." | F4.3 reescrita con R_u, H_u, P(i) = Σ_u PC(i,u) y la macro `\dmed` de la Entrega 1 |
| No alterar decisiones previas | "es importante que no haya cambiado ningna de las decisiones iniciales que habiamos hecho y que el pipeline se mantenga de acuerdo a lo que hemos organizado" | Auditoría con git: solo cambios aditivos. Se marcó como interpretación propia la columna "Mejor" de F4.3, y Diego decidió mantenerla ("De momento mantengamosla") |
| No tocar SQN ni los pipelines | "No quiero que cambie la arquitectura de SQN, de los pipelines ya hechos ni nada" | F4.4 se hizo solo con archivos nuevos. No se modificó el bootstrap preliminar de Elias en `sqn_eval.py` |
| Elegir con criterio propio la bibliografía | "Podrías ayudarme buscando información, navegando en internet? Luego, yo elijo de acuerdo a mi criterio" | Lista de candidatos agrupados por rol, con lo no verificado marcado |
| Verificar una fuente con el paper original | "Logre extraer el paper de Shi et al. Este cita a Lesota?" (con el PDF adjunto) | Se verificó en el texto completo que DNaIR no cita a Lesota, y se extrajeron sus datos para la matriz |
| Cuestionar la recomendación de cola larga irrelevante | "esta podría ser l respuesta para evitar solo dar cosas no populares no tan relevantes porque si?" y "quizas generar populraity/relevance. No tan directo quizas, pero algo así, existe?" | Revisión de literatura sobre calidad del ítem (DNaIR, TIDE), calibración (Steck, Abdollahpouri) y métricas que combinan relevancia y novedad (EPC, IPS) |
| Exigir que no haya errores al subir | "Revisa que esté efectivamente todo lo necesario para subir F4.4. Es importante que no hayan errores." | Verificación del plan, del CI `pr-check`, simulación del merge con `main` y tests sobre el código combinado |
| Comparar con el trabajo del equipo | "Dime bien si esta todo lo que pide la issue y si coincide con lo de mis compañeros." | Se comprobó que el bootstrap de F4.4 da resultados idénticos al de Elias en `sqn_eval.md`. Con datos reales coinciden (SQN − SASRec en nDCG@10: +0,0015, IC [+0,0010; +0,0020]) |
| Cerrar F0 | "revisa todo por favor, y terminemos la F0" | `docs/literature/related_work.md` con 11 papers en 4 grupos y el párrafo de prácticas recurrentes |

## Resumen del prompteado por tarea

**Contexto del repositorio.** Diego pidió explicar el proyecto, el plan maestro, el estado del repo y las
issues ("Necesito que verifiques la carpeta [...] para poder explicarle a alguien que desconoce", "Acabo de
pullear desde git, y viene con un plan ya listo. Podrías explicarmelo?", "precisamente que hacen los scripts
de planning?"). También pidió corregir su nombre en la propuesta de la Entrega 1 ("corrigelo por favor. Es
Diego Lizama").

**F4.1 y F4.2.** Pidió empezar las tareas, revisar si se cumplía la Definition of Done de cada issue
("Dirias que cumple?"), ajustar APLT a la issue y revisar antes del merge. También pidió explicar lo hecho
para poder verificarlo a mano ("Podrías volver a explicarme lo que acabamos de hacer para verificar
manualmente?") y la descripción del PR ("ayudame con el md de la pr", "acortalo").

**F4.3.** Pidió la sección de definiciones formales, exigió coherencia con la notación de la Entrega 1 y una
auditoría de que no se cambiaran decisiones previas.

**F4.4.** Pidió explicar la issue antes de implementarla ("explicamelo y te cuento cómo avanzamos"), aclaró
que no se tocara SQN ni los pipelines, y pidió revisiones de errores y de coherencia con el trabajo del
equipo. Los intervalos con datos reales los generó Elias, porque la construcción de datos en WSL se quedó
sin memoria.

**F0.1.** Pidió buscar bibliografía en internet para elegir con su criterio, preguntó por papers que hubiera
encontrado Elias, aportó el PDF de Shi et al. para verificarlo y pidió cerrar la fase.

**Preguntas conceptuales.** Preguntó si el problema es secuencial, cómo es el diagnóstico actual de SQN, si
la relevancia es graduada y cómo evitar que el modelo recomiende cola larga irrelevante. Las respuestas se
basaron en el código y los reportes del repositorio.

## Qué hizo la herramienta

Leyó el repositorio, los reportes y el plan para explicar el estado del proyecto. Implementó el código y los
tests de F4.1, F4.2 y F4.4, redactó F4.3 (LaTeX) y F0.1 (Markdown), operó git en ramas propias y propuso las
descripciones de los PR. Buscó y leyó papers en internet, en parte con subagentes, y marcó lo que no pudo
verificar. Diego corrió `plan.py`, hizo los push, abrió y mergeó los PR, y decidió qué se mantenía o se
cambiaba. Toda cifra de los reportes sale del código del repositorio, no de texto escrito por la IA.

## Cómo se armó este registro

Es un resumen, no la transcripción completa. Las citas de Diego son textuales. Se omitieron las llamadas a
herramientas, las salidas de comandos y los mensajes automáticos del sistema, y se reemplazaron el correo y
las rutas locales.
