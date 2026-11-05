# Variantes del objetivo TD de SQN

_Generado por `src/report/sqn_td_variants.py`. Corte `val`; el corte `test` no se consulta. **Este reporte no elige la ruta**: marca qué variantes cumplen la lectura fijada en `config/data.yaml -> sequential.sqn.td_study` antes de ver los resultados._

## Pregunta

En [F6.4](sqn_stability.md) Q(s,a) medio sube un escalón en cada sincronización de la red target y no converge con ninguna recompensa, ni con el placebo. ¿Lo corrige el objetivo TD?

- **actual**: F6.2. La red target es una copia congelada que cada 1000 pasos vuelve a ser igual a la online. Justo después de copiar, la red que evalúa a\* tiene el mismo error que la que lo eligió.
- **paper**: Double Q como en Xin et al. (2020, Algoritmo 1). Dos redes aprenden y una moneda decide en cada paso cuál aprende y elige a\*; la otra lo evalúa. Nunca se copian. Recomienda la red `a`. Cada red recibe ~la mitad de las actualizaciones, por eso también se corre con el doble de épocas.
- **top-10**: la copia de F6.2, pero a\* se busca solo entre los 10 ítems que la cabeza supervisada recomendaría en s_{t+1}, no entre ~56k (idea de discrete BCQ, Fujimoto et al. 2019).

Protocolo de F6.4: 1,000 usuarios, hasta 5 épocas (patience 2), una semilla, validación en los mismos 5,000 usuarios. Candidatas B, C de F6.4 y sus placebos. SASRec con el mismo protocolo: nDCG@10 **0.1550**. Dispositivo `mps`.

**Lectura fijada antes de ver resultados:**

1. **Q dejó de crecer**: Q(s,a) medio sube menos de 5% en la última época.
2. **Estable**: además, Q p99 ≤ 1.5 × cota (r_max / (1 − γ)), como en F6.4.
3. **No degrada**: nDCG@10 ≥ 95% del de SASRec.
4. **La recompensa mueve el Top-K**: el top-10 que cambia entre candidata y placebo supera al que cambia entre dos semillas de SASRec.

## Estabilidad de Q y calidad

| Variante | Candidata | nDCG@10 | vs SASRec | Épocas | Q(s,a) medio por época | sube en la última época | E[r]/(1−γ) | Q p99 / cota | gap online−evaluadora | L_Q | ‖∇L_Q‖/‖∇L_s‖ | deja de crecer | estable | no degrada |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| actual (F6.2: copia sincronizada) | B | 0.1536 | -0.9% | 5 | 1.40 → 2.47 → 2.57 → 3.15 → 3.80 | +17.0% | 3.03 | 1.43 | 1.877 | 0.893 | 1.07 | **no** | sí | sí |
| actual (F6.2: copia sincronizada) | C | 0.1554 | +0.2% | 5 | 0.58 → 1.28 → 1.32 → 1.74 → 2.21 | +20.9% | 1.23 | 2.15 | 1.452 | 0.718 | 0.85 | **no** | **no** | sí |
| paper (dos redes alternadas) | B | 0.1273 | -17.9% | 5 | 2.03 → 2.67 → 2.87 → 3.00 → 3.02 | +0.7% | 3.03 | 1.21 | 1.738 | 0.624 | 1.20 | sí | sí | **no** |
| paper (dos redes alternadas), 10 épocas | B | 0.1491 | -3.8% | 10 | 2.03 → 2.65 → 2.87 → 3.03 → 3.07 → 3.02 → 3.03 → 3.01 → 3.01 → 2.93 | -2.6% | 3.03 | 1.26 | 2.343 | 0.818 | 1.08 | sí | sí | sí |
| paper (dos redes alternadas) | C | 0.1375 | -11.3% | 5 | 0.86 → 1.05 → 1.15 → 1.17 → 1.19 | +2.1% | 1.23 | 1.48 | 2.154 | 0.678 | 0.88 | sí | sí | **no** |
| paper (dos redes alternadas), 10 épocas | C | 0.1508 | -2.7% | 10 | 0.86 → 1.05 → 1.14 → 1.17 → 1.19 → 1.17 → 1.16 → 1.15 → 1.13 → 1.12 | -1.5% | 1.23 | 1.49 | 2.612 | 0.693 | 0.77 | sí | sí | sí |
| top-10 (max restringido) | B | 0.1538 | -0.8% | 5 | 1.36 → 2.22 → 2.32 → 2.77 → 3.15 | +11.9% | 3.03 | 1.26 | 1.089 | 0.839 | 1.03 | **no** | sí | sí |
| top-10 (max restringido) | C | 0.1568 | +1.1% | 5 | 0.55 → 0.94 → 1.00 → 1.24 → 1.45 | +14.8% | 1.23 | 1.61 | 0.817 | 0.673 | 0.75 | **no** | **no** | sí |

`E[r]/(1−γ)` es el Q medio que predice el análisis previo de F6.4 si a\* valiera lo mismo que la acción tomada; un Q bien estimado puede quedar algo arriba (el max elige lo mejor), pero nunca sobre la cota. `gap online−evaluadora`: cuánto más vale a\* para la red que lo eligió que para la que lo evalúa.

## ¿La recompensa mueve el Top-K?

| Variante | Candidata | solapamiento con SASRec | top-10 que cambia vs placebo | %ΔMedian: total | %ΔMedian: escala (placebo) | %ΔMedian: contenido | nDCG@10 placebo |
|---|---|---|---|---|---|---|---|
| actual (F6.2: copia sincronizada) | B | 45.3% | 41.2% | +8.3 | +12.9 | -4.6 ✓ | 0.1543 |
| actual (F6.2: copia sincronizada) | C | 48.0% | 40.9% | +5.8 | +11.6 | -5.8 ✓ | 0.1551 |
| paper (dos redes alternadas) | B | 30.7% | 48.2% | +68.8 | +74.1 | -5.3 ✓ | 0.1278 |
| paper (dos redes alternadas) | C | 35.9% | 44.7% | +42.0 | +40.2 | +1.7 | 0.1368 |
| top-10 (max restringido) | B | 45.6% | 41.6% | +13.1 | +13.1 | -0.1 | 0.1544 |
| top-10 (max restringido) | C | 49.0% | 41.7% | +6.3 | +8.5 | -2.2 | 0.1564 |

Ruido de semilla (SASRec semilla 43 vs base): cambia 58.5% del top-10; %ΔMedian +2.7 pp. Columnas de %ΔMedian en puntos porcentuales frente a SASRec: total = candidata − SASRec, escala = placebo − SASRec, contenido = candidata − placebo. `✓`: supera al ruido de semilla (un solo par de semillas, regla de F6.4.1). Una semilla por corrida: es una señal, no una prueba; la sección siguiente lo revisa con más semillas.

## ¿El desplazamiento de popularidad es ruido?

Con un solo par de semillas, el contenido de B y C movía %ΔMedian ~5 pp frente a un ruido de 2,7 pp. Aquí el ruido se estima con 5 semillas de SASRec y 3 permutaciones del placebo de cada candidata (variante actual).

| SASRec semilla | nDCG@10 | %ΔMedian | top-10 compartido con la base |
|---|---|---|---|
| 42 | 0.1550 | +11.7 | 100.0% |
| 43 | 0.1536 | +14.3 | 41.5% |
| 44 | 0.1543 | +22.5 | 41.3% |
| 45 | 0.1534 | +17.8 | 41.7% |
| 46 | 0.1530 | +17.7 | 41.4% |

Entre semillas de SASRec, %ΔMedian tiene desviación estándar **4.1 pp** (rango +11.7 a +22.5), y dos semillas cambian en promedio 58.6% del top-10 (rango 58.3%–58.9%).

| Candidata | %ΔMedian candidata | %ΔMedian placebos | contenido (cand − media placebos) | 2 × sd semillas | fuera del rango de placebos | top-10 que cambia vs placebos | distinguible del ruido |
|---|---|---|---|---|---|---|---|
| B | +20.0 | +24.6 / +20.4 / +28.7 | -4.6 | 8.1 | sí | 41% / 41% / 40% | no |
| C | +17.4 | +23.2 / +16.5 / +21.3 | -2.9 | 8.1 | no | 41% / 41% / 41% | no |

Regla fijada antes de correr estas semillas: distinguible si |contenido| > 2 × sd entre semillas de SASRec y la candidata queda fuera del rango de sus placebos. Los placebos usan la semilla de entrenamiento de la candidata, así que su dispersión solo mide la permutación.

## Para decidir

- **actual (F6.2: copia sincronizada)**: cumple las tres condiciones (deja de crecer, estable, no degrada) en ninguna candidata; el top-10 cambia frente al placebo más que entre semillas en ninguna.
- **paper (dos redes alternadas)**: cumple las tres condiciones (deja de crecer, estable, no degrada) en ninguna candidata; el top-10 cambia frente al placebo más que entre semillas en ninguna.
- **paper (dos redes alternadas), 10 épocas**: cumple las tres condiciones (deja de crecer, estable, no degrada) en B, C.
- **top-10 (max restringido)**: cumple las tres condiciones (deja de crecer, estable, no degrada) en ninguna candidata; el top-10 cambia frente al placebo más que entre semillas en ninguna.
- El desplazamiento de %ΔMedian por el contenido de la recompensa (variante actual) es distinguible del ruido en ninguna candidata.
- La ruta la decide el equipo (F6.3). `paper` vuelve al Algoritmo 1 de Xin et al. (2020); `top-10` se aparta del paper y agrega un hiperparámetro (k). Ambas cambian el objetivo TD de F6.2: la que se adopte va en un ADR.

## Figuras

![fig17_sqn_td_variantes](figures/fig17_sqn_td_variantes.png)

## Limitaciones

- Muestra chica, pocas épocas y una semilla, igual que F6.4: diferencias de nDCG@10 de pocos puntos son ruido.
- En `paper` se evalúa solo la red `a`; el paper no dice con cuál de las dos recomienda.
- `top-10` usa un k fijo; discrete BCQ usa un umbral relativo a la probabilidad del ítem más probable.
- Lo que se adopte debe reentrenarse con 10.000 usuarios y revisarse con las curvas de F6.4.
