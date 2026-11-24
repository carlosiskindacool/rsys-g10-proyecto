# Handoff del proyecto — 2026-11-24

- [Carlos](carlos.md): entrenamientos, frontera del re-ranking y evaluación.
- [Diego](diego.md): recompensa anti-sesgo, escala y pilotos.

Rama de entrega: [f5/parallel-handoff](https://github.com/carlosiskindacool/rsys-g10-proyecto/tree/f5/parallel-handoff).
Implementaciones y handoffs: [PR #130](https://github.com/carlosiskindacool/rsys-g10-proyecto/pull/130),
sobre [PR #128](https://github.com/carlosiskindacool/rsys-g10-proyecto/pull/128), que aporta la suite final. Revisar la rama/PR y fijar un commit común antes de lanzar corridas.
Las decisiones actuales están en ADR-010/011; los estados actualizados, en GitHub y el plan YAML.

## Hilo lógico que compartimos

Pregunta: ¿Puede una variante de SQN con una recompensa sensible al sesgo reducirlo manteniendo calidad
competitiva? Usamos el historial individual de train como referencia; los grupos niche/middle/mainstream,
controlando largo de historial, guían las conclusiones. Se mantiene B=(1,2) como base de relevancia,
adaptada por decisiones de investigación y validation. Se conserva la familia de señal del método,
con parametrización ajustada; no se afirma identidad numérica con el paper.

La corrida adicional C (#129) fue descartada por Elias: no ejecutarla ni bloquear trabajo por ella.
Las candidatas A-E permanecen como historia del estudio de estabilidad, no como una nueva grilla.
La comparación central será B sin penalización frente a B con señal anti-sesgo, bajo condiciones
comparables. El re-ranking por mediana es un control de selección de lista; no reemplaza esa intervención.
SAC de Xin (Self-Supervised Actor-Critic) está implementado y verificado en #124, con dry runs; la
comparación completa #125 sigue pendiente. [Guía y comandos](../docs/sac_xin.md),
[decisión](../docs/decisions/ADR-012-sac-xin.md). La rama de esta extensión es `f10/sac-xin`;
revisar su PR y fijar una versión común antes de correr. Los Q negativos y la escala requieren
coordinación con Diego; los dry runs no seleccionan hiperparámetros ni demuestran mitigación.

La suite final mide magnitud individual del desajuste, dirección, nDCG/Recall y calidad por región
de ítems. ARP/APLT/Coverage/Gini e IPS/JSD no forman parte de las nuevas tablas. No confundir región
de ítem head/middle/tail con grupo de usuario. Ver docs/evaluacion_final.md para fórmulas y elegibilidad.

## Ejecución compartida

Verificar entorno, secuencias y split temporal (los datos y listas generadas no se versionan en Git).
Usar docs/data_layer.md para preparar datos faltantes; no correr make all para este trabajo. Registrar
huella de datos y versión del código. Train fija popularidad/perfiles; validation elige; test solo evalúa
decisiones congeladas. No cambiar arquitectura o presupuesto al repartir configuraciones entre equipos.

Medir una época por equipo y acordar presupuesto por actualizaciones, no solo por tiempo de reloj.
Coordinar modelo/configuración/seed en un manifiesto con responsable, reward/alpha/gamma, lambda/N,
hardware, estado y rutas de artefactos. Usar directorios separados y conservar checkpoints/listas
originales. Guardar configuración, logs, checkpoint y listas/per_user cuando corresponda.

Las implementaciones #118/#119/#122 están verificadas; sus smokes no equivalen a resultados finales.
GRU-CE es un baseline recurrente adaptado, no réplica fiel GRU4Rec. Los modelos actuales tienen una
semilla principal: bootstrap por usuario no reemplaza las réplicas de entrenamiento.

Prepiloto B de SAC ejecutado por Elias, sin repetir SQN-B completo: [reporte](../reports/sac_b_pilot.md) y [configuración candidata más larga](../docs/sac_b_pilot.md). La comparación final #125 sigue parcial.

Alcance vigente de recompensas: [ADR-014](../docs/decisions/ADR-014-dos-candidatas-recompensa.md). Diego define dos penalizaciones y entrena cinco configuraciones iniciales; Carlos selecciona una para los controles. El [control supervisado ponderado](../docs/control_supervisado_ponderado.md) de #127/#121 usa recompensa inmediata y no aprende Q.
