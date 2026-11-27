# Handoff para Diego

Fecha: 2026-11-24. Leer primero [contexto compartido](README.md).

## Primero: pide contexto a tu agente

Antes de ejecutar o editar, copia esta petición a tu agente:

> Lee AGENTS.md, planning/README.md, planning/project_plan.yaml, docs/hilo_logico_investigacion.md,
> docs/decisions/README.md, ADR-010 y ADR-011, docs/data_layer.md, docs/evaluacion_final.md y mi archivo
> de handoff. Consulta también mis issues asignadas en GitHub: lee alcance, Definition of Done,
> estado y Relationships. Dame primero un resumen del estado ACTUAL del trabajo y del hilo lógico
> de la investigación: pregunta principal, comparación central, implementaciones disponibles,
> experimentos realmente ejecutados, pendientes y bloqueos. Distingue smoke, piloto, resultado
> completo y réplicas. Identifica diferencias entre lo que dicen GitHub, el YAML y los archivos.
> Propón qué tarea puedo comenzar ahora y sus comandos; no inventes resultados ni repitas trabajo
> ya implementado. Mantén la pregunta original y las decisiones acordadas.

No tomar el handoff como sustituto de las issues: releerlas antes de empezar y comprobar sus
dependencias. Registrar estados en YAML y Project con planning/plan.py. Los hallazgos importantes
van al hilo lógico, enlazando reportes/corridas reproducibles y separando observación e interpretación.

## Tu prioridad: introducir la señal de mitigación

1. **#49: interfaz de recompensa**, reutilizando RewardLoader/TransitionLoader existentes.
   Mantener B=(1,2) como base; permitir un término de popularidad configurable sin cambiar el encoder.
2. **#50: definir e implementar dos penalizaciones distintas** respecto al historial individual de
   train. Escribir fórmula, hipótesis, sentido, escala y ejemplos contrastados. No basta cambiar alpha
   o reescalar la misma función. Las fórmulas siguen pendientes: r_j,alpha=B-alpha*c_j, j=1,2.
3. **#56 y #57: comprobar/fijar escala de ambas** y dos alphas positivos por candidata antes del piloto.
   Coordinar signo/rango con Elias para SAC y el control supervisado, conservando B fija.
4. **#54: entrenar cinco configuraciones iniciales en validation**: B compartida (alpha=0), dos
   intensidades de c1 y dos de c2. Una semilla común, mismos usuarios, backbone SQN, gamma,
   actualizaciones por red/total y regla de checkpoint. Ver [ADR-014](../docs/decisions/ADR-014-dos-candidatas-recompensa.md).
   Comparar con la suite final y entregar resultados a Carlos para seleccionar una candidata en #64.
   No repetir cada control de gamma/SAC/re-ranking para ambas candidatas.

La penalización por ítem debe tener una hipótesis explícita sobre la mediana de la lista; no hay
garantía de optimizarla exactamente. Tratar ambos sentidos del desajuste o justificar cualquier
asimetría. No dar por bueno recomendar siempre menos popular que el historial.

**C (#129) está fuera del alcance.** No repetir A-E: eran señales de relevancia/estabilidad, no
mitigación. Nuestro experimento mantiene B fija y compara dos penalizaciones respecto al historial y sus intensidades.

## Contrato que debe quedar claro antes del piloto

- Qué son c1/c2, de qué datos de train dependen y cómo tratan medianas cero/unseen; justificar su diferencia.
- Alpha=0 reproduce exactamente la recompensa B; añadir pruebas de este caso y de signos/extremos.
- Rango/normalización de c y de reward, valores finitos y configuración persistida.
- No confundir alpha de reward, peso de L_Q, gamma y lambda del re-ranking; evitar modificarlos
  simultáneamente para interpretar el efecto. Si cambian signo/escala de reward, coordinarlo con
  Elias para los pesos Q de SAC y el control supervisado, sin transformaciones silenciosas.
- Artefactos y presupuesto compatibles con Carlos; no usar test para elegir fórmula ni pesos.

El criterio de selección está implementado en la suite final: reducir magnitud individual del
desajuste con caída relativa de nDCG <=5% frente a SASRec global y en cada grupo. Conservar signo,
distribución, calidad regional, tamaños y elegibilidad. Reportar cuando ningún candidato cumple.

## Trabajo que puedes intercalar

- **#45:** resumir estabilidad/ruido con logs existentes, sin convertirlo en bloqueo del diseño de reward.
- **#121:** entrenar SASRec con CE ponderada por la recompensa inmediata de la candidata seleccionada,
  cuando Elias entregue #127 y #64 fije la configuración. [Especificación](../docs/control_supervisado_ponderado.md).
  Sin Q ni TD/bootstrap; no equivale a SQN gamma0 ni se entrena por cada candidata del piloto.
- **#69:** síntesis de ablaciones cuando existan resultados comparables.
- **#74:** preparar póster con problema/método y espacios para resultados; colaboramos los tres.

## Qué debes compartir

Entregar a Carlos y Elias la ecuación y configuración, pruebas, comando reproducible del piloto,
versiones/datos, seeds, presupuesto y artefactos. Registrar resultados por modelo/grupo/historial,
incluidos nulos y adversos. Actualizar issue/Project/YAML y el hilo lógico con enlaces a reportes
generados. El resumen de tu agente debe indicar claramente qué falta antes de lanzar cada corrida.

## Actualización SAC — 2026-11-24

#124 ya está implementada y verificada; [guía](../docs/sac_xin.md) y ADR-012. SAC reutiliza la
interfaz de recompensa de SQN. Coordina rango/signo de r_alpha y escala con Elias antes de la
comparación: pesos Q negativos invierten la contribución supervisada y no se transforman en silencio.
Los dry runs los registran incluso con B positiva; no equivalen a seleccionar el tratamiento final.
#127 sigue pendiente de implementar tras #49/#50, y #121 espera esa entrega y la selección #64.

## Diagnóstico B para revisar escala — 2026-11-24

El [prepiloto SAC-B](../reports/sac_b_pilot.md) deja CSV de diagnostics/probes para #56/#57. Conserva B y Q crudo; no modifica tu fórmula ni su interfaz. T384 difiere de T128 en la ventana donde se aplican pesos: menor fracción negativa promedio no prueba otra dinámica del crítico. Revisar losses/gradientes además de Q al introducir r_alpha.

## SAC-B completo para interpretar escala — 2026-11-24

La corrida B/T384 terminó: [reporte y curvas](../reports/sac_b_full_comparison.md), [guía](../docs/sac_b_full_training.md). Frente al SQN-B existente, SAC pierde algo de nDCG y aumenta el desajuste; la ventaja del prepiloto no se trasladó al presupuesto completo. El bootstrap mide variación por usuarios, no por semillas. Esto no prueba tu señal anti-sesgo ni cambia #49/#50: B no la incorpora. Usa los diagnósticos de Q/pesos/gradientes para coordinar #56/#57; no asumir que T384 o el comportamiento con B se transferirán sin verificar a r_alpha. #125 sigue parcial.

## Exploración preliminar disponible — 2026-11-25

Elias contribuyó a #50 con [fuentes y propuestas](../docs/research/recompensas_preliminar.md), [sondeo reproducible de train](../reports/reward_candidates_exploration.md) y funciones analíticas probadas. Revisa desviación relativa recortada y distancia simétrica respecto a m_u antes de diseñar desde cero. No están integradas en RewardLoader ni seleccionadas por rendimiento. Las intensidades ilustrativas igualan atenuación media de B: igual alpha sería una comparación de fuerzas distinta. #56/#57 deben revisar/fijar la escala en la muestra del piloto; #54 sigue pendiente. Fuente de usuario en el loader: store.users[self.rows[sel]], sin exigir un user_idx que el batch actual no expone. No cambian tu responsabilidad, la suite o el número de configuraciones.

## 2026-11-26 · Implementación compartida por Elias

Ambas candidatas ya se consumen mediante `--reward-config` en SQN y SAC. Revisar [ADR-015](../docs/decisions/ADR-015-recompensa-por-cancion.md) y reutilizar estos comandos en #56/#57 antes del piloto de #54.

## Escala congelada #56/#57

Para #54 usar únicamente los [cinco comandos y YAML congelados](../reports/f54_calibration/README.md), con una carpeta nueva por configuración. El α de 0.2 de los ejemplos previos se usó para comprobar la interfaz.
