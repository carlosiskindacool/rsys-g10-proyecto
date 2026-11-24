# ADR-013 — Prepiloto SAC-B con presupuesto comparable

Fecha: 2026-11-24. Elias autoriza calibrar SAC con B mientras se define la señal anti-sesgo.
Es avance parcial de #125: no elimina sus dependencias para la comparación final ni cambia su owner.
Elias colabora en este prepiloto; Carlos conserva la comparación final.

La referencia SQN-B ya está entrenada: 10.000 usuarios, 20 épocas, seed42, checkpoint y configuración
persistidos. Se conserva esa corrida y se la evalúa en la cohorte del piloto solo como contexto.
No se interpreta como control de presupuesto de los modelos nuevos.

Se fijan antes de observar resultados dos warm-ups SAC, 128 y 384 actualizaciones, más un control
SQN pequeño. Mismos datos, inicialización/seed, Double Q, arquitectura SASRec, recompensa B, gamma0.5,
Adam/lr0.001, batch512, 1000 usuarios train y 1000 de validation. Cada corrida usa seis épocas con
límite 65536 ejemplos/época: 768 actualizaciones totales. La ventana común de selección comienza
en el paso385, después del mayor warm-up. La paciencia permite completar el presupuesto fijo.
Se mantienen Q crudo, MSE completa y peso TD1; no se prueban transforms de Q, rewards o gammas nuevos.

El control SQN acotado separa diferencias del mecanismo de diferencias de presupuesto. No reemplaza
ni vuelve a ejecutar el entrenamiento completo SQN-B. Se evalúa también el SASRec existente en la
misma cohorte como contexto y para informar la regla de calidad, declarando su mayor presupuesto.

El reporte registra métricas finales globales/grupos/quintiles, intervalos pareados por usuario de
SAC menos control para métricas principales, curvas de calidad/CE/TD/Q, negativos, gradientes y costo.
Los intervalos no miden variación entre semillas. No se usa test. Se conservan modelos, listas,
per_user, configuración, hashes de código/datos y checkpoints elegidos.

Si hay divergencia o peor calidad, se documenta sin ampliar automáticamente el barrido. Este piloto
no prueba mitigación ni congela hiperparámetros para otra recompensa. El re-ranking comparativo,
la señal anti-sesgo seleccionada y el control supervisado quedan pendientes en el alcance completo
de #125. Configuración reproducible: config/sac_b_pilot.yaml.
