# Registro de uso de IA (Claude Code) — Informe Midterm, grupo 10

Conversación de trabajo con Claude Code (modelo Claude Sonnet 5.5, esfuerzo high/extra, Anthropic) durante la
preparación del Midterm. Respalda el Anexo D del informe.

## Decisiones del equipo

Las decisiones de fondo las tomó el usuario Carlos Rupallán. Se adjuntan capturas de pantallas del flujo de la conversación.

| Decisión | Mensaje del usuario | Resultado |
|---|---|---|
| Fijar la versión de torch y la forma de implementar SASRec | "agrega una version estable de torch para desarrollo de fase 5.1 (implementar sasrec en pytorch) en requirements.txt" y, después, el diseño de un adaptador `SASRecRecommender` que hereda de `Recommender` más un dataloader propio | `torch>=2.4`; SASRec que puntúa `s_t` contra todo el catálogo y entra a `evaluate()` sin cambios |
| Medir el costo antes de elegir muestra y salida | Pedido de un script de costo (2.000 usuarios, ventanas 50 y 200, extrapolar a 10–20 mil, comparar softmax completo contra muestreado con una regla práctica) | `reports/sasrec_cost.md`: softmax completo, 10.000 usuarios, ventana 50 provisoria |
| Evaluar con todos los usuarios | Pedido de F5.4: 115.779 usuarios, tabla frente a Random, MostPopular e ItemKNN, también en test, y "no hacer ahora" el análisis de la brecha por largo de historial | `reports/sasrec_eval.md` y curvas de entrenamiento; el análisis por tramos quedó fuera |
| Estructurar el SQN y el bucle de entrenamiento | F6.2: cabezal Q sobre SASRec con los hiperparámetros de F5.3, pérdida TD como función aparte, `sqn_step_loss` apoyada en la pérdida de SASRec, y un objeto `SQNStep` con contador interno (código pegado por el usuario) "registra esta decision justificando que no requiere modificar train_loop" | `src/models/sqn/` y decisión registrada en la bitácora; al implementarlo se vio que `train_loop` y el adaptador aún construían `TrainLoader` y `SASRec`, y se anotó como pendiente |
| Conectar el entrenamiento con valores provisorios | "[...] definir valor de la recompensa: utilicemos una definicion valor temporal [...] definir valores temporales de γ = 0,5 y elegir every por estabilidad [...] la idea es poder hacer una implementacion mínima de f6.3 parcial para que otro compañero pueda entrenar y avanzar mientras esperamos a diego con f6.4" | Recompensa 1/5 (tipo Xin et al.), γ = 0,5 y `target_every` = 1000 por una prueba corta; todos marcados como provisorios |
| Elegir por estabilidad y no por décimas de nDCG | "Con 1.000 usuarios y una semilla, las diferencias serán pequeñas. En F5.3 las 11 configuraciones quedaron dentro del ruido (~2%). En este caso elige por estabilidad (que Q no se dispare) y por diferencias claras, no por décimas de nDCG." | Regla de decisión fijada antes de ver resultados, en el script, la configuración y la bitácora |

## Qué hizo la herramienta

Implementó de forma automática, siguiendo las indicaciones del usuario:

- **SASRec (F5.1–F5.4):** el modelo y su adaptador a la interfaz `Recommender`, el cargador de datos, el script
  de costo, el bucle de entrenamiento con parada temprana y checkpoint, la búsqueda de hiperparámetros, las
  curvas de entrenamiento y la evaluación con todos los usuarios, con sus reportes y figuras generados desde
  el código.
- **Transiciones y SQN (F6.1–F6.3 parcial):** las transiciones offline (s_t, a_t, s_{t+1}), el cabezal Q, la
  pérdida TD con Double Q-learning y máscara de ítems no escuchados, el paso `SQNStep` con red target, la
  conexión con el bucle, el entrenamiento completo con valores provisorios y el script de búsqueda de recompensa,
  γ y `target_every` con su diagnóstico de la escala de Q. Corrió la búsqueda en dos rondas.
- **Pruebas y verificación:** tests para cada pieza (hasta 114 pasando), pruebas cortas antes de cada corrida
  larga y la detección de un error propio (dropout no soportado en MPS al calcular el estado siguiente).
- **Operación del repositorio:** ramas, commits convencionales, PRs sin mergear, doble registro del avance con
  `plan.py` y entradas en la bitácora de decisiones. Avisó cuando un merge dejó trabajo fuera de `main`.

Las decisiones de diseño, los valores provisorios y la regla de elección las puso el usuario; la herramienta
propuso opciones con su evidencia. Toda cifra sale del código del repositorio, no de texto escrito por la IA.

## Captura del registro

![Captura 1](<chats_claude_carlos/Screenshot 2026-11-05 at 11.49.16 PM.png>)

![Captura 2](<chats_claude_carlos/Screenshot 2026-11-05 at 11.49.36 PM.png>)

![Captura 3](<chats_claude_carlos/Screenshot 2026-11-05 at 11.53.29 PM.png>)

![Captura 4](<chats_claude_carlos/Screenshot 2026-11-05 at 11.53.43 PM.png>)

![Captura 5](<chats_claude_carlos/Screenshot 2026-11-05 at 11.53.50 PM.png>)

![Captura 6](<chats_claude_carlos/Screenshot 2026-11-05 at 11.53.57 PM.png>)

![Captura 7](<chats_claude_carlos/Screenshot 2026-11-05 at 11.54.13 PM.png>)

![Captura 8](<chats_claude_carlos/Screenshot 2026-11-05 at 11.54.23 PM.png>)

![Captura 9](<chats_claude_carlos/Screenshot 2026-11-05 at 11.54.36 PM.png>)

![Captura 10](<chats_claude_carlos/Screenshot 2026-11-05 at 11.54.58 PM.png>)

![Captura 11](<chats_claude_carlos/Screenshot 2026-11-05 at 11.55.22 PM.png>)

![Captura 12](<chats_claude_carlos/Screenshot 2026-11-05 at 11.56.21 PM.png>)

![Captura 13](<chats_claude_carlos/Screenshot 2026-11-05 at 11.56.29 PM.png>)

![Captura 14](<chats_claude_carlos/Screenshot 2026-11-05 at 11.56.59 PM.png>)

![Captura 15](<chats_claude_carlos/Screenshot 2026-11-05 at 11.57.09 PM.png>)

![Captura 16](<chats_claude_carlos/Screenshot 2026-11-05 at 11.58.08 PM.png>)

![Captura 17](<chats_claude_carlos/Screenshot 2026-11-05 at 11.58.30 PM.png>)

![Captura 18](<chats_claude_carlos/Screenshot 2026-11-05 at 11.58.35 PM.png>)

![Captura 19](<chats_claude_carlos/Screenshot 2026-11-05 at 11.58.52 PM.png>)

![Captura 20](<chats_claude_carlos/Screenshot 2026-11-05 at 11.59.02 PM.png>)

![Captura 21](<chats_claude_carlos/Screenshot 2026-11-05 at 11.59.32 PM.png>)

![Captura 22](<chats_claude_carlos/Screenshot 2026-11-05 at 11.59.41 PM.png>)

![Captura 23](<chats_claude_carlos/Screenshot 2026-11-06 at 12.00.19 AM.png>)

![Captura 24](<chats_claude_carlos/Screenshot 2026-11-06 at 12.00.52 AM.png>)

![Captura 25](<chats_claude_carlos/Screenshot 2026-11-06 at 12.01.19 AM.png>)

![Captura 26](<chats_claude_carlos/Screenshot 2026-11-06 at 12.01.27 AM.png>)

![Captura 27](<chats_claude_carlos/Screenshot 2026-11-06 at 12.01.52 AM.png>)

![Captura 28](<chats_claude_carlos/Screenshot 2026-11-06 at 12.02.21 AM.png>)

![Captura 29](<chats_claude_carlos/Screenshot 2026-11-06 at 12.02.31 AM.png>)

![Captura 30](<chats_claude_carlos/Screenshot 2026-11-06 at 12.02.46 AM.png>)

![Captura 31](<chats_claude_carlos/Screenshot 2026-11-06 at 12.03.02 AM.png>)

![Captura 32](<chats_claude_carlos/Screenshot 2026-11-06 at 12.03.15 AM.png>)

![Captura 33](<chats_claude_carlos/Screenshot 2026-11-06 at 12.03.45 AM.png>)

![Captura 34](<chats_claude_carlos/Screenshot 2026-11-06 at 12.03.53 AM.png>)

![Captura 35](<chats_claude_carlos/Screenshot 2026-11-06 at 12.04.12 AM.png>)

![Captura 36](<chats_claude_carlos/Screenshot 2026-11-06 at 12.04.22 AM.png>)
