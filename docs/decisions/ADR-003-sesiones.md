# ADR-003 — Trayectorias continuas por usuario, sin cortes de sesión

- **Estado:** decidida
- **Fecha:** 2026-11-01
- **Decidió:** Elias Ayaach (track A), a partir del análisis de F1.4
- **Tarea:** F1.4 ([#16](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/16))
- **Evidencia:** [`reports/sessions.md`](../../reports/sessions.md), generado por `src/report/sessions.py`
- **Configuración:** `episodes.session_gap_minutes: null` en `config/data.yaml`

## Contexto

Music4All-Onion no trae `session_id`. El plan pedía decidir si cortar las secuencias por inactividad (por
ejemplo, 30 minutos) o mantener trayectorias continuas, según lo que mejor represente el estado del usuario
para el modelo elegido (SASRec, ADR-001) y para SQN, cuyas transiciones van de un descubrimiento al siguiente
(ADR-002).

## Evidencia

Sobre 5.000 usuarios al azar (10,8M eventos), con un corte de 30 minutos de inactividad:

| Medida | Valor |
|---|---|
| Escuchas por sesión (mediana) | 2 |
| Sesiones con una sola escucha | 44,5% |
| Sesiones sin ningún descubrimiento | 71,2% |
| Descubrimientos consecutivos separados por más de 30 min | 49,4% |
| Descubrimientos consecutivos separados por más de 1 día | 23,3% |

## Decisión

**Cada usuario es una única trayectoria continua, sin cortes por sesión.** El estado `s_t` es la ventana de
los últimos eventos del usuario, aunque crucen pausas largas, y el episodio de RL es toda su trayectoria en
train.

## Por qué

- **Las sesiones serían casi vacías para el RL.** Con 71% de sesiones sin descubrimientos y la mitad de los
  descubrimientos consecutivos separados por más de 30 minutos, casi ningún episodio por sesión tendría dos
  puntos de decisión seguidos: SQN se quedaría sin transiciones `s_t → s_{t+1}`.
- **SASRec está pensado para historiales por usuario**, no para sesiones cortas.
- **El sesgo se mide contra el perfil de largo plazo.** %ΔMedian compara con todo el historial de train del
  usuario, así que el estado debe poder reflejar ese gusto de largo plazo.
- **El horizonte ya es corto.** Con `γ = 0,5` (Xin et al.), una transición que cruza una pausa larga no
  propaga valor muy lejos.

## Consecuencias

- **F5.2 (ventana de contexto):** la ventana se mide en eventos. Las últimas 50 escuchas abarcan una mediana de
  ~21 sesiones, ~110 días y ~15 ítems nuevos; las últimas 200, ~76 sesiones, ~289 días y ~47 ítems nuevos.
- **F6.1 (transiciones):** las transiciones conectan descubrimientos consecutivos aunque estén separados por
  días.
- **Extensión posible, no para el Midterm:** darle al modelo el tiempo transcurrido entre escuchas como
  información adicional (por ejemplo, un embedding del hueco temporal). Si se prueba, sería una variante
  arquitectónica (F10), no un cambio de esta decisión.
- `episodes` está fuera de la huella de `sequences`: la decisión no obliga a reconstruir las secuencias.
