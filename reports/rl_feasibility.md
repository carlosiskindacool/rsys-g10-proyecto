# Factibilidad de la extensión con Reinforcement Learning (SQN)

_Generado por `src/data/sequences.py`. **No se implementa SQN en H1**: este reporte solo determina si los datos lo permitirían._

## 1. Qué necesita el método

Xin et al. (2020), *Self-Supervised Reinforcement Learning for Recommender Systems*, entrenan sobre secuencias de interacción por usuario

```
x1 -> x2 -> ... -> xt -> x_{t+1}
```

donde el estado se construye con el historial previo y el siguiente ítem observado hace de acción. Requisitos concretos: (i) un orden temporal por usuario, (ii) secuencias suficientemente largas, (iii) poder separar train/test de forma temporal.

## 2. Qué hay en los datos

| Medida | Valor |
|---|---|
| Eventos con timestamp | 252,984,396 |
| Usuarios con eventos | 119,140 |
| Tracks distintos | 56,512 |
| Timestamps faltantes o vacíos | 0 |
| Rango temporal | 1970-01-01 01:00:36 — 2020-03-20 12:59:51 |
| Eventos con timestamp repetido dentro del mismo usuario | 95,915 (0.038%) |
| Eventos fuera del orden del archivo | 2,361,732 (0.93%) |

Granularidad del timestamp: segundos (`YYYY-MM-DD HH:MM:SS`). El archivo viene **agrupado por usuario** y mayoritariamente ordenado por tiempo descendente, pero no del todo: 2,361,732 eventos (0.93%) rompen ese orden. Es decir, **no basta con invertir el bloque**: hay que ordenar explícitamente dentro de cada usuario. Como los bloques son pequeños (mediana de 468 eventos), el costo es despreciable y no hace falta un sort global de 253M filas.

**Anomalía detectada:** el timestamp mínimo del archivo es `1970-01-01 01:00:36`, es decir el epoch de Unix. Afecta a **1 usuario** de 119,140. El percentil 1 de la primera escucha es de 2006, así que es un valor centinela aislado, no un problema sistemático; aun así hay que filtrarlo antes de construir secuencias. **NEEDS DECISION**: descartar esos eventos o descartar al usuario completo.

## 3. Largo de secuencia

| media | p25 | mediana | p75 | p90 | máx |
|---|---|---|---|---|---|
| 2,123 | 104 | 468 | 2,255 | 5,543 | 243,384 |

| Umbral | Usuarios con ≥ k eventos | % |
|---|---|---|
| 5 | 116,831 | 98.1% |
| 10 | 114,400 | 96.0% |
| 20 | 110,367 | 92.6% |
| 50 | 101,265 | 85.0% |
| 100 | 90,270 | 75.8% |

![Largo de secuencia](figures/fig5_largo_de_secuencia.png)

## 4. Split temporal

- Ventana de actividad por usuario: mediana 1,032 días, p25 382, p75 2,150, máx 17,242.
- Usuarios con ventana ≥ 30 días: 96.6%; ≥ 365 días: 75.9%.
- Es viable tanto un corte temporal global (una fecha de corte común) como *leave-last-n* por usuario, que es el protocolo habitual en la literatura secuencial.

## 5. Veredicto

Umbrales propios de este reporte (no del paper): {'min_users_seq10': 10000, 'max_tie_rate': 0.05, 'min_median_len': 20}

| Requisito | Estado |
|---|---|
| Timestamps presentes y completos | sí (0 faltantes) |
| Orden sin ambigüedad | empates en 0.038% de los eventos |
| Secuencias suficientemente largas | mediana 468 eventos |
| Masa de usuarios con ≥10 eventos | 114,400 (96.0%) |
| Split temporal posible | sí |

## **SQN FEASIBILITY: GO**

Justificación cuantitativa: hay 252,984,396 eventos ordenables de 119,140 usuarios, con una mediana de 468 eventos por usuario y 114,400 usuarios (96.0%) por encima de 10 eventos. Los timestamps están completos (0 faltantes) y la tasa de empates exactos dentro de un usuario es 0.038%.

### Limitaciones del propio dato

1. **Empates de timestamp**: cuando dos eventos del mismo usuario comparten segundo, el orden entre ellos es arbitrario. Hay que fijar una regla de desempate determinista y declararla.
2. **Sin sesiones explícitas**: no hay `session_id`. Si el modelo las necesita, habría que inferirlas por hueco temporal (p. ej. 30 min de inactividad), que es una decisión del equipo, no un dato. **NEEDS DECISION.**
3. **Escala**: 253M eventos no caben en memoria. Entrenar SQN exigirá submuestrear usuarios o truncar secuencias (lo habitual: las últimas N interacciones por usuario).
4. Last.fm registra scrobbles, no recomendaciones aceptadas: la 'acción' que observa el agente es consumo del usuario, no una respuesta a una política de recomendación. Es la misma limitación de offline RL que asume Xin et al. al entrenar sobre logs.

## 6. Cambio pendiente para el Midterm: pasar a split temporal

Esta es la tarea de infraestructura que hay que resolver **antes** de entrenar SQN. Queda documentada aquí para no descubrirla a mitad del Midterm.

**Qué pasa hoy.** El split de H1 es aleatorio dentro de cada usuario: un 80% de sus ítems va a train y un 20% a test, elegidos al azar. Para Random, MostPopular e ItemKNN es correcto, porque ninguno distingue el antes del después. Para un modelo secuencial es fuga de información: al predecir una interacción de 2016 el modelo ya habría visto lo que el usuario escuchó en 2020.

```
SPLIT ALEATORIO (H1)         SPLIT TEMPORAL (Midterm)
 15  16  17  18  19  20       15  16  17  18  19  20
 TR  TE  TR  TE  TR  TR       TR  TR  TR  TR  TR  TE
```

**Consecuencia sobre las comparaciones.** El split aleatorio es bastante más fácil: los ítems de test están rodeados de ítems de train de la misma época y del mismo momento de gusto del usuario. Poner el nDCG de SQN (temporal) al lado del nDCG de ItemKNN de H1 (aleatorio) no compara modelos, compara protocolos. **Hay que reevaluar los tres baselines bajo el split temporal** antes de comparar nada con SQN.

Hay un segundo motivo propio de este proyecto: la popularidad también depende del tiempo. Hoy `P(i)` se calcula sobre train, pero train contiene escuchas posteriores a los ítems de test, de modo que la medida incorpora información del futuro. Es aceptable y estándar para H1 con modelos no secuenciales; el split temporal además la vuelve causalmente limpia.

**Qué hay que construir.** La tabla de interacciones actual es `(user_idx, item_idx, play_count)` y **no tiene tiempo**: proviene del archivo de counts. Los timestamps viven en el archivo de 253M eventos. Falta un barrido en streaming de ese archivo que derive, por cada par (usuario, track), su primera y última escucha. Es una sola pasada de ~12 minutos, se guarda una vez en `data/processed/` y a partir de ahí el split temporal (corte global por fecha, o *leave-last-n* por usuario) es inmediato. `src/data/split.py` ya está parametrizado por configuración, así que es agregar un modo, no reescribir la capa de datos.

**Decisión tomada para H1:** se mantiene el split aleatorio 80/20, que es lo que pide la entrega. El barrido de timestamps y el split temporal quedan como **primera tarea del Midterm**.

