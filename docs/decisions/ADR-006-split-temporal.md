# ADR-006 — Split temporal por usuario sobre los descubrimientos

- **Estado:** decidida (detalla la regla "80/10/10 por usuario" del plan maestro)
- **Fecha:** 2026-11-01
- **Decidió:** Elias Ayaach (track A), al implementar F1.5
- **Tarea:** F1.5 ([#17](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/17))
- **Código:** `src/data/temporal_split.py` (`make temporal-split`); configuración en `temporal_split` de
  `config/data.yaml`

## Contexto

El plan maestro pide reemplazar el split aleatorio de H1 por un split temporal Train/Val/Test,
"inicialmente 80/10/10 por usuario o una variante equivalente", para que validation permita ajustar
hiperparámetros sin tocar test. Falta fijar sobre qué se cuentan los porcentajes, qué pasa con las
re-escuchas y qué usuarios entran.

## Decisión

1. **Los porcentajes se cuentan sobre los descubrimientos de cada usuario** (primeras escuchas, ADR-002), en
   orden cronológico: el primer ~80% va a train, el siguiente ~10% a val y el último ~10% a test. Son lo que el
   modelo predice y lo que se evalúa, así que cada tramo queda con una cantidad de objetivos proporcional.
2. **Cada evento pertenece al tramo del último descubrimiento ocurrido hasta él.** Una re-escucha queda en el
   tramo donde sucede y es solo contexto. Por construcción, ningún evento de val o test es anterior a un evento
   de train del mismo usuario.
3. **Val y test reciben al menos 1 descubrimiento** por usuario (redondeo hacia arriba en .5); train se queda
   con el resto.
4. **Entran los usuarios con al menos 5 descubrimientos**, el mismo mínimo de H1 (`min_interactions: 5`, que
   allí contaba ítems distintos: la misma cantidad). Los demás quedan fuera del split, como en H1.
5. **Train se guarda como pares `(user_idx, item_idx, play_count)` con las escuchas dentro de la ventana de
   train**, con el mismo esquema que el train de H1. Así los baselines clásicos y la popularidad (F1.6) se
   reutilizan sin cambios, y `P(i)` solo cuenta escuchas de train.

## Consecuencias

- Los modelos secuenciales leen las secuencias de F1.1 y cortan cada usuario con `boundaries.parquet`
  (`train_end`, `val_end`): el estado de un ejemplo de val puede usar todo el historial previo, incluido train.
- Los baselines clásicos usan `train.parquet` y se evalúan contra los descubrimientos de `test.parquet`, con
  `exclude_seen` como en H1 (ADR-002).
- **Ítems sin datos de entrenamiento (cold-start) son casi inexistentes.** Lo que está en el test de un usuario
  nunca está en su train (son descubrimientos), pero los modelos lo aprenden del train de los demás. Solo 98
  ítems (0,17% del catálogo) no tienen ninguna escucha en train; 96 de ellos aparecen en test, en 1.341
  descubrimientos (0,027%), y 94 en val, en 532 (0,011%). Ningún modelo salvo Random puede recomendarlos, y el efecto es despreciable.
  Los ítems con 20 usuarios o menos en train aparecen en el 2,8% de los descubrimientos de test: son la cola
  larga, donde los modelos saben menos, y de ahí sale la hipótesis F8.7 (recompensa por escasez de datos).
- **Limitación: el corte es por usuario, no por fecha global.** El train de un usuario puede contener escuchas
  posteriores al test de otro, así que la popularidad y las señales colaborativas pueden incluir información
  de fechas posteriores a algunos tests. Es el protocolo habitual *leave-last* de la literatura secuencial y
  evita dejar sin datos a los usuarios activos en épocas distintas (2005–2020). Un corte global por fecha
  queda como chequeo de robustez posible en F15.
