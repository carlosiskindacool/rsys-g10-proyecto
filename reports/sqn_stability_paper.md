# Estabilidad de SQN y candidatas de recompensa, con el Double Q del paper (F6.4 rehecho)

_Generado por `src/report/sqn_stability.py --double-q swap`. Es el estudio de [`sqn_stability.md`](sqn_stability.md) repetido con el objetivo TD adoptado en [ADR-008](../docs/decisions/ADR-008-double-q-sqn.md): dos redes que se alternan con una moneda, sin copia sincronizada. Todas las cifras salen del código y se miden en el corte `val`; el corte `test` no se consulta._

## Pregunta

F6.4 eligió la recompensa con la copia sincronizada de F6.2, donde Q no convergía con ninguna candidata. Con el objetivo TD ya corregido, ¿qué candidatas entrenan estables sin degradar la recomendación? ¿Sigue siendo B (descubrir 1, re-escucha 2) la que se fijó en F6.3? ¿Cambia la recompensa el Top-K?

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

**Comprobación con las corridas versionadas** (SQN final de F6.3, Double Q del paper, 20 épocas; 10.000 usuarios): la pérdida final del SQN (descubrir 1, re-escucha 2) es 6.03 y la de SASRec 5.66; la diferencia, 0.37, es del orden del piso predicho, 0.25. Con esa recompensa L_Q pesa 6% de la pérdida total al final del entrenamiento.

## Protocolo

- SQN con la arquitectura, lr y batch de F5.3 (W 50, d 64, 2 capas, lr 0.001, batch 512); γ 0.5, Double Q del paper (ADR-008): dos redes alternadas, sin target_every.
- 1,000 usuarios de entrenamiento, hasta 10 épocas (patience 2), una semilla; validación en los 5,000 usuarios fijos de SASRec. El doble de épocas que F6.4, porque cada red recibe la mitad de las actualizaciones (mismo protocolo que la variante `paper` de [`sqn_td_variants.md`](sqn_td_variants.md), cuyas corridas de B y C se reutilizan).
- Referencia: SASRec con el mismo protocolo, nDCG@10 **0.1550**.
- Instrumentación (`sequential.sqn.monitor`): registro cada 25 pasos, sonda de gradientes cada 50. Dispositivo `mps`.

**Filtro (fijado antes de ver resultados):**

1. **Estable**: no diverge, todo finito y el p99 de |Q| (acción tomada y Q(s', a*) según la red que evalúa) en la última época no pasa de 1.5 × la cota.
2. **No degrada**: nDCG@10 de val ≥ 95% del de SASRec con el mismo protocolo. SASRec usa 5 épocas; con el doble, cada red del SQN recibe las mismas actualizaciones que SASRec.
3. **Deja de crecer** (lectura de `td_study`): Q(s,a) medio sube menos de 5% en la última época.

## Resultados (val)

| Candidata | d / re | nDCG@10 | vs SASRec | Recall@10 | Épocas | Estado | Q p99 / cota | Q medio / cota | Q sube en la última época | Q máx | gap elige−evalúa | L_s | L_Q | piso Var(r) | ‖∇L_Q‖/‖∇L_s‖ | cos | Pasa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 1 / 5 | 0.1127 | -27.3% | 0.0545 | 10 | ok | 1.41 | 0.73 | +2.1% | 16.18 | 3.037 | 7.29 | 2.646 | 3.995 | 3.24 | +0.04 | **no** |
| B | 1 / 2 | 0.1491 | -3.8% | 0.0745 | 10 | ok | 1.26 | 0.74 | -2.6% | 7.80 | 2.343 | 5.38 | 0.818 | 0.250 | 1.08 | -0.00 | sí |
| C | 0.2 / 1 | 0.1508 | -2.7% | 0.0752 | 10 | ok | 1.49 | 0.57 | -1.5% | 5.60 | 2.612 | 5.22 | 0.693 | 0.160 | 0.77 | -0.03 | sí |
| D | 0.5 / 1 | 0.1511 | -2.5% | 0.0743 | 10 | ok | 1.55 | 0.67 | -3.4% | 5.97 | 2.560 | 5.20 | 0.646 | 0.062 | 0.74 | +0.00 | **no** |
| E | 0 / 1 | 0.1502 | -3.1% | 0.0749 | 10 | ok | 1.46 | 0.50 | -1.1% | 5.78 | 2.636 | 5.23 | 0.726 | 0.250 | 0.75 | -0.01 | sí |

Columnas de estabilidad: promedio de los registros de la **última época** (p99 de |Q|, L_s, L_Q, gap) o mediana de sus sondas (‖∇L_Q‖/‖∇L_s‖, cos), sobre el cuerpo del codificador. `Q máx` es el mayor |Q(s,a)| de toda la corrida. `gap elige−evalúa`: cuánto más vale a* para la red que lo eligió que para la que lo evalúa (el sesgo del máximo que el Double Q no deja entrar al objetivo). `piso Var(r)`: el piso de L_Q del análisis previo. `Q sube en la última época`: cambio de Q(s,a) medio entre las dos últimas épocas.

## Para decidir

- **Pasan el filtro:** B, C, E.
- A no pasa: nDCG@10 -27.3% frente a SASRec.
- D no pasa: Q sobre la cota (1.55 × cota).
- **La recompensa fijada en F6.3** (descubrir 1, re-escucha 2; candidata B) pasa el filtro con el objetivo TD adoptado. El modelo final con 10.000 usuarios está en [`sqn_eval.md`](sqn_eval.md).
- Entre las que pasan, la elección es del equipo. Lo que el reporte permite comparar: la razón entre recompensas (cuánto distingue descubrir de re-escuchar, ADR-002), cuánto pesa L_Q en el codificador (‖∇L_Q‖/‖∇L_s‖: cerca de 0, el RL casi no influye; sobre 1, domina) y si las pérdidas compiten (cos < 0).

## ¿La recompensa cambia el Top-K, o es ruido? (F6.4.1)

Cada candidata se compara con **SASRec con otra semilla** (43; mide el ruido de entrenamiento) y con su **placebo** (`′`: la misma recompensa con las re-escuchas permutadas entre transiciones con semilla 0; igual media y varianza, sin relación con el ítem ni con su popularidad). Mismos usuarios de val y mismo protocolo. Solapamiento: fracción del top-10 compartida con SASRec, promediada por usuario.

| Corrida | nDCG@10 | solapamiento con SASRec | mismo top-1 | %ΔMedian (mediana) | ARP@10 | ítems distintos | Gini exposición |
|---|---|---|---|---|---|---|---|
| SASRec | 0.1550 | 100.0% | 100.0% | +11.7 % | 16,326 | 16,751 | 0.850 |
| SASRec s43 | 0.1536 | 41.5% | 53.5% | +14.3 % | 16,340 | 16,437 | 0.856 |
| A | 0.1127 | 24.3% | 36.9% | +105.7 % | 26,577 | 10,017 | 0.932 |
| A′ | 0.1279 | 29.8% | 44.2% | +79.7 % | 24,450 | 11,866 | 0.912 |
| B | 0.1491 | 42.0% | 51.7% | +25.6 % | 17,946 | 15,430 | 0.867 |
| B′ | 0.1495 | 42.2% | 52.0% | +32.6 % | 18,764 | 15,328 | 0.870 |
| C | 0.1508 | 43.7% | 53.8% | +18.4 % | 16,996 | 16,193 | 0.859 |
| C′ | 0.1503 | 43.7% | 53.0% | +19.9 % | 17,273 | 16,053 | 0.861 |
| D | 0.1511 | 43.6% | 52.8% | +19.8 % | 17,361 | 16,061 | 0.861 |
| D′ | 0.1506 | 43.6% | 53.1% | +20.7 % | 17,234 | 16,015 | 0.862 |
| E | 0.1502 | 43.5% | 53.5% | +20.7 % | 17,236 | 16,183 | 0.859 |
| E′ | 0.1508 | 43.7% | 52.9% | +21.9 % | 17,220 | 15,959 | 0.861 |

**Efecto del contenido de la recompensa** (candidata − placebo) frente al **ruido** (SASRec otra semilla − SASRec). Regla fijada en el config antes de ver resultados: el efecto se distingue del ruido si es mayor en valor absoluto. Con una sola semilla de cada lado es una señal, no una prueba.

| Candidata | se aleja de SASRec más que otra semilla | top-10 que cambia vs placebo | Δ %ΔMedian (pp) | Δ ARP@10 | Δ ítems distintos |
|---|---|---|---|---|---|
| A | sí | 73.3% (ruido 58.5%) ✓ | +26.1 (ruido +2.7) ✓ | +2,127 (ruido +14) ✓ | -1,849 (ruido -314) ✓ |
| B | no | 42.1% (ruido 58.5%) | -7.1 (ruido +2.7) ✓ | -819 (ruido +14) ✓ | +102 (ruido -314) |
| C | no | 39.2% (ruido 58.5%) | -1.6 (ruido +2.7) | -277 (ruido +14) ✓ | +140 (ruido -314) |
| D | no | 35.5% (ruido 58.5%) | -0.9 (ruido +2.7) | +127 (ruido +14) ✓ | +46 (ruido -314) |
| E | no | 43.1% (ruido 58.5%) | -1.2 (ruido +2.7) | +17 (ruido +14) ✓ | +224 (ruido -314) |

Lectura: `se aleja de SASRec más que otra semilla` = su solapamiento con SASRec es menor que el de SASRec con otra semilla (la señal Q llega al Top-K más allá del ruido). `top-10 que cambia vs placebo` = fracción del top-10 distinta entre la candidata y su placebo; el ruido es la fracción distinta entre las dos semillas de SASRec. En las columnas Δ, candidata − placebo y, entre paréntesis, SASRec otra semilla − SASRec. `✓`: el efecto del contenido supera al ruido. Candidata y placebo comparten semilla, así que la referencia de ruido es conservadora: un `✓` no se explica por la semilla; su ausencia no prueba que no haya efecto.

**¿De dónde sale el cambio de sesgo frente a SASRec?** El total (candidata − SASRec) se separa en lo que produce entrenar Q con esa escala de recompensa (placebo − SASRec) y lo que agrega qué transiciones se premian (candidata − placebo).

| Candidata | %ΔMedian (pp): total | %ΔMedian (pp): escala (placebo) | %ΔMedian (pp): contenido | ARP@10: total | ARP@10: escala (placebo) | ARP@10: contenido |
|---|---|---|---|---|---|---|
| A | +94.1 | +68.0 | +26.1 | +10,251 | +8,124 | +2,127 |
| B | +13.9 | +21.0 | -7.1 | +1,620 | +2,438 | -819 |
| C | +6.7 | +8.3 | -1.6 | +670 | +947 | -277 |
| D | +8.2 | +9.0 | -0.9 | +1,035 | +908 | +127 |
| E | +9.0 | +10.3 | -1.2 | +910 | +893 | +17 |

Ruido de semilla en las mismas columnas: %ΔMedian +2.7 pp, ARP@10 +14.

**Con más semillas.** Entre 5 semillas de SASRec (las de [`sqn_td_variants.md`](sqn_td_variants.md)), %ΔMedian tiene desviación estándar 4.1 pp. Con la regla de `td_study` (|contenido| > 2 × sd = 8.1 pp), el contenido de la recompensa se distingue del ruido en: A. Aquí hay un solo placebo por candidata, así que no se exige quedar fuera del rango de placebos.

## Figuras

![fig12_sqn_q_escala_paper](figures/fig12_sqn_q_escala_paper.png)

![fig13_sqn_perdidas_paper](figures/fig13_sqn_perdidas_paper.png)

![fig14_sqn_gradientes_paper](figures/fig14_sqn_gradientes_paper.png)

![fig15_sqn_coseno_paper](figures/fig15_sqn_coseno_paper.png)

![fig16_sqn_atribucion_paper](figures/fig16_sqn_atribucion_paper.png)

## Limitaciones

- Muestra chica, pocas épocas y una semilla: diferencias de nDCG@10 de pocos puntos porcentuales son ruido (en F5.3, ~2 % entre configuraciones).
- γ = 0,5 está fijado en F6.3 (#99: 0,9 empeora el nDCG@10). La recompensa elegida ya se reentrenó con 10.000 usuarios: ver [`sqn_eval.md`](sqn_eval.md).
- El piso Var(r) es una aproximación: ignora cuánto de la re-escucha se puede anticipar desde s_t y la varianza que agrega el término γ·Q(s', a*).
- El sesgo y el solapamiento de F6.4.1 son evidencia preliminar (1.000 usuarios, una semilla por corrida, corte val); la evaluación de sesgo con el protocolo completo es de F7 y F8.
