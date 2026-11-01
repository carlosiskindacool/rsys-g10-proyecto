# ¿Sesiones o trayectorias continuas? (F1.4)

_Generado por `src/report/sessions.py` sobre 5,000 usuarios al azar (seed 0) de `data/processed/sequences/`: 10,793,972 eventos. Insumo de [ADR-003](../docs/decisions/ADR-003-sesiones.md)._

## Huecos entre escuchas consecutivas

Percentiles 10/25/50/75/90/99, en minutos: 3.2, 4.4, 11.2, 57.2, 1,073.5, 12,651.7.

| Hueco | % de los huecos |
|---|---|
| > 30 min | 31.9% |
| > 1 h | 24.6% |
| > 6 h | 15.4% |
| > 1 día | 7.3% |
| > 1 semana | 1.3% |

## Sesiones con corte de 30 minutos de inactividad

| Medida | Valor |
|---|---|
| Sesiones por usuario (mediana) | 188 |
| Escuchas por sesión, p25/p50/p75/p90 | 1.0, 2.0, 3.0, 7.0 |
| Sesiones con una sola escucha | 44.5% |
| Duración de sesión en minutos, p50/p90 | 4.5, 50.1 |
| Descubrimientos por sesión, p50/p75/p90 | 0.0, 1.0, 2.0 |
| Sesiones sin ningún descubrimiento | 71.2% |

## Huecos entre descubrimientos consecutivos (puntos de decisión del RL, ADR-002)

Percentiles 50/75/90, en minutos: 28.6, 1,295.9, 7,223.7. Separados por más de 30 min: 49.4%; por más de 1 día: 23.3%.

## Qué abarca una ventana de contexto

| Ventana (últimos eventos) | Sesiones (mediana) | Días (mediana) | Ítems nuevos (mediana) |
|---|---|---|---|
| 50 | 21 | 110.3 | 15 |
| 200 | 76 | 289.1 | 47 |
