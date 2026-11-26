# ADR-015 · Recompensa por canción respecto al historial observado

26 de noviembre de 2026 · Implementación de #49 y #50 sobre ADR-010 y ADR-014.

## Fundamento

En su feedback del 8 de noviembre (IIC3675, Rodrigo Toro Icarte, §§3.2–3.3),
el profesor ubica la acción en la siguiente canción escuchada. Su ejemplo
suma un bono binario si la popularidad de la canción cae bajo la mediana
histórica, con signo guiado por el diagnóstico del modelo base. También pide
considerar desviaciones en ambos sentidos. En [la evaluación de SASRec](../../reports/final_metrics_val.md)
la mediana con signo es positiva en niche, middle y mainstream, pero el
percentil 25 es negativo en cada grupo. Un bono uniforme por rareza podría
acentuar el desajuste para parte de los usuarios.

## Decisión

Para cada descubrimiento observado entrenamos con `r = B − α·c`. B vale 1 y
sube a 2 si la canción vuelve a escucharse dentro de train. P es el total
de reproducciones de la canción en train y m la mediana de P sobre canciones
distintas del historial de train del usuario. Son referencias históricas fijas
para un experimento offline. Las dos adaptaciones continuas son propias del proyecto.

| Identificador | Costo para m positivo | Hipótesis |
| --- | --- | --- |
| relative_clipped | `min(abs(P/m − 1), 1)` | Igual desviación porcentual en ambas direcciones cuesta lo mismo. Satura desde el doble. |
| symmetric_ratio | `abs(P − m)/(P + m)` | Doble y mitad tienen el mismo costo. Distingue intensidades superiores al doble. |

El costo carece de unidades y está en [0,1]. α es finito y no negativo,
expresado en unidades de B. El rango teórico de r es [1−α,2]. Si el perfil
falta, es no finito o m≤0, el ejemplo recibe B y el batch de mitigación lo
identifica con `profile_valid=False`. P=0 con m válido da costo 1. Con α=0
se recupera exactamente B. Se registran familia, α, B y versión
`profile_median_v1` en `config.json` para reconstruir la corrida.

La señal por ítem favorece canciones cercanas al perfil. Una lista con
extremos balanceados también puede tener la mediana correcta. Por ello se evalúa
el Top-10 y la calidad por grupo. La referencia de reordenamiento optimiza el
desajuste de mediana dentro del Top-100 usando λ; el profesor había sugerido
optimizar composición head/middle/tail y evaluar mediana. Nuestra elección
de mediana permite comparar métodos en el mismo objetivo de lista.
El historial observado incluye efectos de exposición previa.

## Reproducción y comparación

Las [dos configuraciones de ejemplo](../../config/reward_relative_clipped.yaml)
usan α=0.2 para verificar la integración. La segunda está en
[reward_symmetric_ratio.yaml](../../config/reward_symmetric_ratio.yaml).
Usar directorios nuevos en cada ejecución.

```bash
.venv/bin/python -m src.models.sqn.train --reward-config config/reward_relative_clipped.yaml --run-dir /tmp/profile-sqn-01 --n-users 20 --n-val-users 20 --max-epochs 1 --limit 256
.venv/bin/python -m src.models.sac.train --dry-run --reward-config config/reward_symmetric_ratio.yaml --device cpu --run-dir /tmp/profile-sac-01 --n-users 20 --n-val-users 20 --max-epochs 1 --limit 64 --batch-size 16 --warmup-updates 2
```

[Prueba de recarga del Top-10](../../reports/profile_reward_smoke.json).
[Estudio de escala y referencias primarias](../research/recompensas_preliminar.md).
#56/#57 fijan dos intensidades comparables por familia con train. En #54 se
compara B con las cuatro variantes de SQN usando la misma semilla, usuarios,
presupuesto por red y total, γ, batch y selección de checkpoint en validación.
Primero se miden las listas originales (λ=0); la frontera de reordenamiento
permite después comparar calidad y desajuste al modificar la selección final.
