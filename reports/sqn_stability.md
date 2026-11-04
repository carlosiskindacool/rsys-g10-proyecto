# Estabilidad de SQN y candidatas de recompensa (F6.4)

_Generado por `src/report/sqn_stability.py`. Todas las cifras salen del código y se miden en el corte `val` ([ADR-007](../docs/decisions/ADR-007-protocolo-evaluacion.md)); el corte `test` no se consulta. **Este reporte no elige la recompensa**: marca qué candidatas pasan un filtro fijado antes de ver los resultados y deja la decisión al equipo (se fija en F6.3)._

## Pregunta

La recompensa provisoria (descubrir 1, re-escuchar 5) deja Q sobre su cota teórica y baja el nDCG@10 frente a SASRec (#99). ¿Es por la **razón** entre las dos recompensas o por su **escala**? ¿Qué candidata entrena estable sin degradar la recomendación?

## Análisis previo (sin entrenar)

En la muestra de entrenamiento (1,000 usuarios, 334,040 transiciones) una fracción **p = 0.517** de los descubrimientos se vuelve a escuchar dentro de train. Con recompensa `d` al descubrir y `d + Δ` si además se re-escucha:

- **Media** d + pΔ y **varianza** p(1−p)Δ². La varianza es ruido que Q(s_t, a_t) no puede explicar si desde s_t no se anticipa la re-escucha: es, en orden de magnitud, el **piso de L_Q**, y ese error entra al codificador compartido junto con L_s.
- La parte constante `d` solo suma d / (1 − γ) a todos los Q: **agranda la escala sin distinguir ítems**.
- Xin et al. (2020, §4.1.4) usan γ = 0,5 y razón compra/click 5, sin fijar valores absolutos; en §4.3.1 el rendimiento cae con razones altas, que atribuyen a la inestabilidad de las actualizaciones TD.

Diseño: razón {5, 2} × escala {la de #98/#99, máximo 1}, más una candidata sin parte constante.

| Candidata | descubrir | re-escucha | razón | E[r] | Var(r) ≈ piso de L_Q | Q medio ≈ E[r]/(1−γ) | parte constante de Q | cota de Q |
|---|---|---|---|---|---|---|---|---|
| A | 1 | 5 | 5 | 3.07 | 3.995 | 6.14 | 2.00 | 10.0 |
| B | 1 | 2 | 2 | 1.52 | 0.250 | 3.03 | 2.00 | 4.0 |
| C | 0.2 | 1 | 5 | 0.61 | 0.160 | 1.23 | 0.40 | 2.0 |
| D | 0.5 | 1 | 2 | 0.76 | 0.062 | 1.52 | 1.00 | 2.0 |
| E | 0 | 1 | ∞ | 0.52 | 0.250 | 1.03 | 0.00 | 2.0 |

**Comprobación con las corridas versionadas** (10.000 usuarios, 10 épocas): la pérdida final del SQN (descubrir 1, re-escucha 5) es 10.00 y la de SASRec 5.66; la diferencia, 4.34, es del orden del piso predicho, 4.00. Con esa recompensa L_Q pesa 43% de la pérdida total al final del entrenamiento.

## Protocolo

- SQN con la arquitectura, lr y batch de F5.3 (W 50, d 64, 2 capas, lr 0.001, batch 512); γ 0.5, target_every 1000 (provisorios de `sequential.sqn`).
- 1,000 usuarios de entrenamiento, hasta 5 épocas (patience 2), una semilla; validación en los 5,000 usuarios fijos de SASRec. Mismo protocolo que la búsqueda de #99, para que las cifras se puedan cruzar.
- Referencia: SASRec con el mismo protocolo, nDCG@10 **0.1550**.
- Instrumentación (`sequential.sqn.monitor`): registro cada 25 pasos, sonda de gradientes cada 50. Dispositivo `mps`.

**Filtro (fijado antes de ver resultados):**

1. **Estable**: no diverge, todo finito y el p99 de |Q| (acción tomada y Q_target(s', a*)) en la última época no pasa de 1.5 × la cota.
2. **No degrada**: nDCG@10 de val ≥ 95% del de SASRec con el mismo protocolo.

## Resultados (val)

| Candidata | d / re | nDCG@10 | vs SASRec | Recall@10 | Épocas | Estado | Q p99 / cota | Q medio / cota | salto por sync / cota | último / primer salto | Q máx | gap online−target | L_s | L_Q | piso Var(r) | ‖∇L_Q‖/‖∇L_s‖ | cos | Pasa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 1 / 5 | 0.1237 | -20.2% | 0.0595 | 5 | ok | 1.28 | 0.72 | 0.17 | 1.07 | 16.35 | 3.319 | 6.90 | 2.576 | 3.995 | 2.61 | -0.35 | **no** |
| B | 1 / 2 | 0.1536 | -0.9% | 0.0767 | 5 | ok | 1.43 | 0.87 | 0.22 | 0.86 | 8.42 | 1.877 | 5.48 | 0.893 | 0.250 | 1.07 | -0.05 | sí |
| C | 0.2 / 1 | 0.1554 | +0.2% | 0.0782 | 5 | ok | 2.15 | 0.99 | 0.24 | 1.11 | 6.09 | 1.452 | 5.38 | 0.718 | 0.160 | 0.85 | -0.02 | **no** |
| D | 0.5 / 1 | 0.1554 | +0.2% | 0.0774 | 5 | ok | 2.16 | 1.07 | 0.28 | 0.98 | 5.99 | 1.515 | 5.36 | 0.690 | 0.062 | 0.81 | -0.01 | **no** |
| E | 0 / 1 | 0.1551 | +0.1% | 0.0777 | 5 | ok | 2.14 | 0.94 | 0.21 | 1.28 | 6.78 | 1.415 | 5.40 | 0.753 | 0.250 | 0.85 | -0.01 | **no** |

Columnas de estabilidad: promedio de los registros de la **última época** (p99 de |Q|, L_s, L_Q, gap) o mediana de sus sondas (‖∇L_Q‖/‖∇L_s‖, cos), sobre el cuerpo del codificador (bloques, layer norm y posiciones). `Q máx` es el mayor |Q(s,a)| de toda la corrida. `gap online−target` mide cuánto sobreestima la red online el valor que la target asigna a a*. `piso Var(r)` es el piso de L_Q predicho por el análisis previo. `salto por sync / cota`: cuánto sube Q(s,a) medio en cada sincronización de la red target (cada 1000 pasos), promedio sobre las sincronizaciones y dividido por la cota. `último / primer salto`: si la iteración contrae, cada salto es ~γ veces el anterior, así que con n saltos este cociente debería rondar γ^(n−1).

## Para decidir

- **Pasan el filtro:** B.
- A no pasa: nDCG@10 -20.2% frente a SASRec.
- C no pasa: Q sobre la cota (2.15 × cota).
- D no pasa: Q sobre la cota (2.16 × cota).
- E no pasa: Q sobre la cota (2.14 × cota).
- **Q no converge en A, B, C, D, E** (5 de 5): en cada una de las 3 sincronizaciones de la target, Q(s,a) medio sube un salto que no se achica (último / primer salto 1.07, 0.86, 1.11, 0.98, 1.28; con contracción sería ~0.25). El filtro mira dónde está Q al final de la corrida, no si dejó de crecer: con más pasos (10.000 usuarios, más sincronizaciones) Q seguiría subiendo. Los placebos saltan lo mismo (salto medio / cota A′ 0.15, B′ 0.22, C′ 0.24, D′ 0.27, E′ 0.21), así que el crecimiento no depende de qué transiciones se premian. La recompensa no lo corrige; lo controlan γ y target_every, que siguen provisorios.
- Entre las que pasan, la elección es del equipo. Lo que el reporte permite comparar: la razón entre recompensas (cuánto distingue descubrir de re-escuchar, ADR-002), cuánto pesa L_Q en el codificador (‖∇L_Q‖/‖∇L_s‖: cerca de 0, el RL casi no influye; sobre 1, domina) y si las pérdidas compiten (cos < 0).

## ¿La recompensa cambia el Top-K, o es ruido? (F6.4.1)

Cada candidata se compara con **SASRec con otra semilla** (43; mide el ruido de entrenamiento) y con su **placebo** (`′`: la misma recompensa con las re-escuchas permutadas entre transiciones con semilla 0; igual media y varianza, sin relación con el ítem ni con su popularidad). Mismos usuarios de val y mismo protocolo. Solapamiento: fracción del top-10 compartida con SASRec, promediada por usuario.

| Corrida | nDCG@10 | solapamiento con SASRec | mismo top-1 | %ΔMedian (mediana) | ARP@10 | ítems distintos | Gini exposición |
|---|---|---|---|---|---|---|---|
| SASRec | 0.1550 | 100.0% | 100.0% | +11.7 % | 16,326 | 16,751 | 0.850 |
| SASRec s43 | 0.1536 | 41.5% | 53.5% | +14.3 % | 16,340 | 16,437 | 0.856 |
| A | 0.1237 | 29.1% | 43.4% | +69.4 % | 22,355 | 11,796 | 0.912 |
| A′ | 0.1324 | 31.6% | 47.2% | +63.1 % | 22,102 | 12,161 | 0.908 |
| B | 0.1536 | 45.3% | 55.9% | +20.0 % | 17,194 | 15,443 | 0.867 |
| B′ | 0.1543 | 45.5% | 56.4% | +24.6 % | 17,760 | 15,360 | 0.869 |
| C | 0.1554 | 48.0% | 58.8% | +17.4 % | 16,881 | 15,987 | 0.861 |
| C′ | 0.1551 | 48.0% | 58.1% | +23.2 % | 17,584 | 15,629 | 0.866 |
| D | 0.1554 | 48.3% | 59.4% | +19.3 % | 17,026 | 15,871 | 0.863 |
| D′ | 0.1570 | 48.4% | 58.5% | +16.8 % | 16,950 | 16,024 | 0.861 |
| E | 0.1551 | 47.6% | 58.8% | +19.1 % | 17,063 | 15,945 | 0.862 |
| E′ | 0.1550 | 48.1% | 58.4% | +19.2 % | 16,872 | 15,958 | 0.862 |

**Efecto del contenido de la recompensa** (candidata − placebo) frente al **ruido** (SASRec otra semilla − SASRec). Regla fijada en el config antes de ver resultados: el efecto se distingue del ruido si es mayor en valor absoluto. Con una sola semilla de cada lado es una señal, no una prueba.

| Candidata | se aleja de SASRec más que otra semilla | top-10 que cambia vs placebo | Δ %ΔMedian (pp) | Δ ARP@10 | Δ ítems distintos |
|---|---|---|---|---|---|
| A | sí | 70.0% (ruido 58.5%) ✓ | +6.3 (ruido +2.7) ✓ | +253 (ruido +14) ✓ | -365 (ruido -314) ✓ |
| B | no | 41.2% (ruido 58.5%) | -4.6 (ruido +2.7) ✓ | -566 (ruido +14) ✓ | +83 (ruido -314) |
| C | no | 40.9% (ruido 58.5%) | -5.8 (ruido +2.7) ✓ | -702 (ruido +14) ✓ | +358 (ruido -314) ✓ |
| D | no | 35.4% (ruido 58.5%) | +2.5 (ruido +2.7) | +76 (ruido +14) ✓ | -153 (ruido -314) |
| E | no | 44.0% (ruido 58.5%) | -0.1 (ruido +2.7) | +190 (ruido +14) ✓ | -13 (ruido -314) |

Lectura: `se aleja de SASRec más que otra semilla` = su solapamiento con SASRec es menor que el de SASRec con otra semilla (la señal Q llega al Top-K más allá del ruido). `top-10 que cambia vs placebo` = fracción del top-10 distinta entre la candidata y su placebo; el ruido es la fracción distinta entre las dos semillas de SASRec. En las columnas Δ, candidata − placebo y, entre paréntesis, SASRec otra semilla − SASRec. `✓`: el efecto del contenido supera al ruido. Candidata y placebo comparten semilla, así que la referencia de ruido es conservadora: un `✓` no se explica por la semilla; su ausencia no prueba que no haya efecto.

**¿De dónde sale el cambio de sesgo frente a SASRec?** El total (candidata − SASRec) se separa en lo que produce entrenar Q con esa escala de recompensa (placebo − SASRec) y lo que agrega qué transiciones se premian (candidata − placebo).

| Candidata | %ΔMedian (pp): total | %ΔMedian (pp): escala (placebo) | %ΔMedian (pp): contenido | ARP@10: total | ARP@10: escala (placebo) | ARP@10: contenido |
|---|---|---|---|---|---|---|
| A | +57.7 | +51.5 | +6.3 | +6,029 | +5,776 | +253 |
| B | +8.3 | +12.9 | -4.6 | +868 | +1,434 | -566 |
| C | +5.8 | +11.6 | -5.8 | +555 | +1,258 | -702 |
| D | +7.6 | +5.2 | +2.5 | +700 | +624 | +76 |
| E | +7.5 | +7.5 | -0.1 | +737 | +546 | +190 |

Ruido de semilla en las mismas columnas: %ΔMedian +2.7 pp, ARP@10 +14.

## Figuras

![fig12_sqn_q_escala](figures/fig12_sqn_q_escala.png)

![fig13_sqn_perdidas](figures/fig13_sqn_perdidas.png)

![fig14_sqn_gradientes](figures/fig14_sqn_gradientes.png)

![fig15_sqn_coseno](figures/fig15_sqn_coseno.png)

![fig16_sqn_atribucion](figures/fig16_sqn_atribucion.png)

## Limitaciones

- Muestra chica, pocas épocas y una semilla: diferencias de nDCG@10 de pocos puntos porcentuales son ruido (en F5.3, ~2 % entre configuraciones).
- γ y target_every quedan en sus valores provisorios; la candidata elegida debe reentrenarse con 10.000 usuarios (`python -m src.models.sqn.train`) y revisarse con estas mismas curvas antes de cerrar F6.3.
- El piso Var(r) es una aproximación: ignora cuánto de la re-escucha se puede anticipar desde s_t y la varianza que agrega el término γ·Q(s', a*).
- El sesgo y el solapamiento de F6.4.1 son evidencia preliminar (1.000 usuarios, una semilla por corrida, corte val); la evaluación de sesgo con el protocolo completo es de F7 y F8.
