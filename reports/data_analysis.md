# Análisis y validación de datos — Music4All-Onion (Moscati et al., CIKM 2022)

_Generado por `src/data/audit.py` (seed=42). Toda cifra proviene del código ejecutado._

## 1. Fuente y archivos

- Zenodo record **6609677**, licencia **CC BY 4.0**, acceso abierto y descarga directa.
- Archivos usados en H1:

| Archivo | Tamaño | md5 | Rol |
|---|---|---|---|
| `userid_trackid_count.tsv.bz2` | 525 MB | `314b51196a9c8f333c7fefc0711760a1` | pares únicos (user, track) + nº de escuchas |
| `userid_trackid_timestamp.tsv.bz2` | 2,109 MB | `dfe82201036765f7463e6f3ce3d0f991` | escuchas individuales con timestamp (Fase 9 / RL) |
| `id_genres_tf-idf.tsv.bz2` | 3 MB | `a742b5fa1d2e2ce780101773e57bb7f5` | tf-idf de géneros — disponible, **no usado en H1** |

## 2. Esquema y validación de formato

`userid_trackid_count.tsv.bz2` — TSV con encabezado, 3 columnas:

| Columna | Tipo observado | Nota |
|---|---|---|
| `user_id` | entero | id numérico del usuario de Last.fm |
| `track_id` | cadena de 16 caracteres alfanuméricos | id del track; es la clave con los archivos de features |
| `count` | entero | **nº de escuchas del usuario sobre ese track, provisto por el dataset** |

- Valores nulos en todo el archivo: **0**.
- Rango de `count`: 1 – 60,863.
- Duplicados de `(user_id, track_id)`: **0** → el par es clave primaria.
- No existe `artist_id` ni ningún atributo de ítem en los archivos de interacción. Tampoco hay país, edad ni género del usuario.

### Contraste con lo que declara el README oficial

| Medida | Declarado | Observado | ¿Coincide? |
|---|---|---|---|
| Usuarios | 119,140 | 119,140 | sí |
| Tracks | 56,512 | 56,512 | sí |
| Filas (pares user-track) | 50,016,042 | 50,016,042 | sí |
| Escuchas totales | 252,984,396 | 252,984,396 | sí |

**Verificación cruzada clave:** la suma de la columna `count` da 252,984,396, exactamente el número de escuchas individuales que el dataset declara en `userid_trackid_timestamp.tsv.bz2`. Es decir, `count` **es** un play count real y los dos archivos son consistentes entre sí: no hay que inferir que una fila equivale a una escucha.

## 3. Tamaño y dispersión

| Medida | Valor |
|---|---|
| Usuarios | 119,140 |
| Ítems (catálogo) | 56,512 |
| Interacciones (pares únicos) | 50,016,042 |
| Escuchas (suma de `count`) | 252,984,396 |
| Escuchas por interacción (media) | 5.06 |
| Densidad | 0.7429% |
| Sparsity | 99.2571% |
| Ítems sin ninguna escucha en train | 3 |

## 4. Distribuciones

Ítems distintos por usuario y usuarios por ítem. Las filas de ítem se miden sobre train (es la única partición que puede caracterizar popularidad).

| Distribución | media | p25 | mediana | p75 | p90 | máx |
|---|---|---|---|---|---|---|
| Ítems por usuario (dataset completo) | 420 | 53 | 175 | 534 | 1,118 | 12,269 |
| Ítems por usuario (train) | 346 | 47 | 150 | 441 | 910 | 9,815 |
| Usuarios por ítem (train) | 708 | 114 | 347 | 855 | 1,713 | 19,891 |
| `play_count` por ítem (train) | 3,582 | 499 | 1,510 | 3,972 | 8,472 | 188,407 |

### Usuarios por umbral de actividad (dataset completo)

| Umbral | Usuarios con ≥ k ítems | % |
|---|---|---|
| 2 | 118,234 | 99.2% |
| 5 | 115,780 | 97.2% |
| 10 | 112,062 | 94.1% |
| 20 | 105,704 | 88.7% |
| 50 | 90,675 | 76.1% |

`split.min_interactions = 5` (efectivo 5): quedan **115,780 usuarios evaluables** de 119,140 (3,360 excluidos, 2.8%).

## 5. Concentración de popularidad y long tail

Medido sobre train, con `popularity = play_count`.

| Medida | Valor |
|---|---|
| Escuchas concentradas en el top 1% de ítems | 13.7% |
| Escuchas concentradas en el top 5% de ítems | 35.4% |
| Escuchas concentradas en el top 10% de ítems | 50.1% |
| Escuchas concentradas en el top 20% de ítems | 67.9% |
| Gini de la popularidad | 0.653 |
| Ítems *head* (primer 50% de la masa) | 5,633 (10.0% del catálogo visto) |
| Ítems *tail* (último 20% de la masa) | 38,995 (69.0%) |

![Actividad por usuario](figures/fig1_interacciones_por_usuario.png)

![Long tail](figures/fig2_long_tail.png)

## 6. Definición de popularidad: qué métrica y por qué

El dataset permite dos definiciones de P(i), ambas calculadas **solo sobre train**:

| Métrica | Definición | Mediana | Máx |
|---|---|---|---|
| `play_count` | suma de `count` del ítem | 1,510 | 188,407 |
| `unique_user_count` | usuarios distintos del ítem | 347 | 19,891 |

- Correlación de Spearman entre ambas: **ρ = 0.964**. Ordenan el catálogo casi igual, pero `play_count` distingue entre un tema que 1.000 personas oyeron una vez y uno que 1.000 personas oyeron cien veces.
- Como `(user, track)` es clave primaria del archivo, *número de interacciones del ítem* y *usuarios únicos* son **la misma cantidad**: no son dos alternativas distintas.
- **Elección para el experimento principal: `play_count`**, porque es la definición P(i) que usa Lesota et al. (suma de reproducciones) y porque el dataset la provee explícitamente. `unique_user_count` queda calculada en `item_popularity.parquet` para repetir el análisis como chequeo de robustez.

## 7. Split

- 80/20 por usuario, `seed=42`, configurable en `config/data.yaml`.
- Cada usuario evaluable aporta al menos 1 ítem a train y 1 a test.
- train 40,006,409 pares · test 10,001,413 pares · ratio real 0.8000.
- Guardado en `data/processed/splits/seed_42/`, con huella de configuración: si cambia cualquier decisión relevante, se reconstruye solo.
- **El orden es `dataset -> split -> popularity(train)`.** Ninguna estadística de popularidad, ni los perfiles de usuario, ni los terciles usan test.

## 8. Perfiles de usuario (niche / middle / mainstream)

`mainstreaminess(u)` = median de la popularidad de los ítems del historial de train. Terciles, con desempate determinista por `user_idx`.

| Grupo | Usuarios | Ítems en train (mediana) | Mainstreaminess mediana | rango |
|---|---|---|---|---|
| niche | 38,594 | 173 | 5,050 | 140 – 6,704 |
| middle | 38,593 | 231 | 8,250 | 6,704 – 10,097 |
| mainstream | 38,593 | 98 | 12,914 | 10,097 – 74,077 |

Separación mainstream/niche (cociente de medianas): **2.6×**.
Aviso: los terciles son *relativos a esta población*, no una definición absoluta de 'nicho'.

## 9. Veredicto para estudiar popularity bias

Umbrales propios de este reporte (no del paper): {'top10_mass': 0.33, 'gini': 0.5, 'min_users': 5000, 'min_items': 5000}

| Dataset | user | item | count | timestamp | secuencia | análisis de popularidad | factibilidad SQN |
|---|---|---|---|---|---|---|---|
| Music4All-Onion | sí | sí | sí (`count`, explícito) | sí (archivo aparte) | sí | **GO** | ver `reports/rl_feasibility.md` |

**GO.** El top 10% de los ítems concentra 50.1% de las escuchas y el Gini es 0.653: hay una cola larga clara que medir. Hay 115,780 usuarios evaluables y 56,509 ítems con señal en train.

## 10. Limitaciones

1. **El catálogo ya viene filtrado.** Los 56.512 tracks son los que tienen features multimodales en Music4All-Onion, no el catálogo completo de Last.fm. La cola fría real del servicio es mucho más larga que la que observamos, así que nuestras cifras de concentración son una **cota inferior** del sesgo de popularidad real.
2. Solo 3 ítems del catálogo no aparecen en train: casi no hay cold start de ítem, lo que facilita a los modelos colaborativos y vuelve a apuntar a que el catálogo está pre-filtrado.
3. **Sin metadatos de usuario** (país, edad, género): no podemos replicar el eje de género de Lesota et al. ni hacer cortes demográficos. El corte disponible es niche/middle/mainstream, construido solo desde el comportamiento en train.
4. **Sin `artist_id`**: todo el análisis es a nivel de track. No se puede agregar por artista.
5. Las escuchas vienen de Last.fm vía scrobbling: registran lo que el usuario reprodujo en cualquier aplicación, no recomendaciones aceptadas. Popularidad aquí es consumo observado.
6. `count` agrega todo el historial sin ventana temporal; el archivo de counts por sí solo no permite saber *cuándo* ocurrieron las escuchas (eso vive en el archivo de timestamps).

