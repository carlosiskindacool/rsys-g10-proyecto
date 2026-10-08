# Calidad de datos — Deezer (Zenodo 13309698)

_Generado por `src/data/validate.py`; todas las cifras se miden, nada se asume._

## a) Formato de DEEZER_GLOBAL.inter

- Encabezado crudo: `['user_id:token', 'item_id:token', 'artist_id:token']` (estilo RecBole: sufijo `:token`; se renombra a `user_id,item_id,artist_id`).
- Separador: coma. Sin timestamp ni conteos (**no hay orden temporal**: el split solo puede ser aleatorio por usuario).
- Tipos: todas las columnas son enteros no negativos en texto ({'user_id': True, 'item_id': True, 'artist_id': True}); se leen como `str` y se conservan los IDs originales.
- Valores vacíos: 0.

## b) Tamaño e integridad

| Medida | Observado | Esperado |
|---|---|---|
| Filas (streams) | 4,033,216 | ~4 M |
| Usuarios únicos en .inter | 29,981 | 30.000 |
| Filas en user_country.csv | 30,000 | 30.000 |
| Ítems únicos | 565,343 | ~565.000 |
| Artistas únicos | 58,631 | — |
| Duplicados exactos (user,item,artist) | 1,602,337 (39.7%) | — |
| Duplicados (user_id,item_id) | 1,603,824 (39.8%) | — |
| Pares (user,item) repetidos con artist_id distinto | 1,487 | — |
| Ítems con >1 artist_id | 63,284 (11.2%) | — |
| Artistas con >1 item_id | 28,629 | — |

Interpretación: las filas repetidas son re-escuchas (streams), no errores; el 4 M son *streams*, los pares únicos son 2,429,392. La Tabla 2 del paper se reproduce contando streams (filas), por eso `interactions` conserva `n_streams`.
El mapeo ítem→artista **no es funcional** (ítems con hasta 3 artistas): `artist_id` no se usa como clave de nada en esta capa. **needs decision** si algún integrante necesita artistas.

### Usuarios

- user_country.csv: 30,000 filas, 29,981 user_id únicos; reparto por fila: {'FR': 10000, 'BR': 10000, 'DE': 10000}.
- **17 user_id aparecen con más de un país** (colisión de ids entre los tres sub-datasets): ['3676', '5997', '6124', '6800', '6957', '13370', '15348', '18424', '18577', '21458', '21634', '21905', '23661', '26796', '27018', '29387', '29788'].
  Suman 15,389 streams. No es posible saber a qué país pertenece cada stream. Config actual `users.country_conflict=drop` (**needs decision**).
- user_id en .inter ausentes de user_country: 0; en user_country sin interacciones: 0.
- Por tanto 30.000 usuarios *no* se cumple como usuarios únicos: hay 29,981; tras excluir conflictos: 29,964.

## c) Clave de join de los metadatos

| Fuente | filas | ids únicos | ids ≤ max(artist_id) | cobertura de ítems (clave item_id) | cobertura de artistas (clave artist_id) | streams cubiertos item_id | streams cubiertos artist_id |
|---|---|---|---|---|---|---|---|
| origin | 460,506 | 460,506 | 10.6% | 81.5% | 83.0% | 86.7% | 89.5% |
| active | 460,506 | 460,506 | 10.6% | 81.5% | 83.0% | 86.7% | 89.5% |
| musicbrainz | 460,506 | 460,506 | 10.6% | 81.5% | 83.0% | 86.7% | 89.5% |

- Las tres fuentes comparten exactamente el mismo conjunto de ids: True; todos son item_id existentes en .inter: True; el id máximo es 565,342 (los artist_id llegan solo a 58,630).
- La cobertura por `artist_id` es un artefacto numérico (los artist_id caen dentro del rango de los item_id) y la Tabla 2 (abajo) la desmiente.

## d) Normalización de países

user_country: valores {'FR': 10000, 'BR': 10000, 'DE': 10000}; no mapeados: 0.

| Fuente | valores distintos | 0/vacío → UNKNOWN | mapeados | sin mapear (valores / filas) |
|---|---|---|---|---|
| origin | 189 | 43.9% | 55.9% | 29 / 909 |
| active | 129 | 51.6% | 48.4% | 4 / 137 |
| musicbrainz | 176 | 37.4% | 62.6% | 8 / 221 |

Regla: `0` y vacío → `UNKNOWN` (nunca cuenta como extranjero). Valores sin regla → `UNMAPPED` (se tratan como sin etiqueta válida para 'local', no se infieren). **Valores no mapeados (needs decision, sobre todo entidades históricas):**

- **origin**: `West Germany` (318); `Soviet Union` (103); `Czechoslovakia` (79); `Republic of China (1912–1949)` (69); `Federal Republic of Yugoslavia` (49); `Turkish Republic of Northern Cyprus` (49); `Russian Empire` (45); `Socialist Federal Republic of Yugoslavia` (33); `Basque Country` (27); `First Republic of Austria` (24); `Austrian Empire` (18); `German Empire` (14); `Holy Roman Empire` (14); `Kingdom of France` (10); `Kingdom of Italy` (9); `Kingdom of Prussia` (8); `United Arab Republic` (7); `German Reich` (7); `Austria-Hungary` (5); `Yugoslavia` (4); `Republic of Venice` (3); `Kingdom of England` (3); `Kingdom of Württemberg` (3); `Ukrainian Soviet Socialist Republic` (2); `Republic of Genova` (2); `Empire of Japan` (1); `Kingdom of Naples` (1); `Catalonia` (1); `Congress Poland` (1)
- **active**: `CS` (131); `ge` (2); `SW` (2); `SU` (2)
- **musicbrainz**: `XG` (79); `XE` (49); `SU` (47); `XW` (20); `YU` (18); `XC` (5); `CS` (2); `AN` (1)

## e) Reproducción de la Tabla 2 del paper

Streams = filas de .inter (sin los 17 usuarios en conflicto). Celdas: `observado (paper) ✓/✗`, tolerancia ±2 pts. Columnas: Activity / Origin / MusicBrainz.

### Join con `item_id`: REPRODUCE

| País | Medida | Activity | Origin | MusicBrainz |
|---|---|---|---|---|
| FR | streams con etiqueta | 76.5 (76) ✓ | 75.3 (75) ✓ | 76.4 (76) ✓ |
| FR | local entre etiquetados | 50.1 (50) ✓ | 34.9 (34) ✓ | 38.5 (38) ✓ |
| DE | streams con etiqueta | 61.2 (60) ✓ | 62.7 (62) ✓ | 69.9 (69) ✓ |
| DE | local entre etiquetados | 40.3 (40) ✓ | 30.3 (30) ✓ | 33.8 (33) ✓ |
| BR | streams con etiqueta | 41.6 (41) ✓ | 36.5 (36) ✓ | 38.2 (38) ✓ |
| BR | local entre etiquetados | 48.2 (48) ✓ | 37.5 (37) ✓ | 38.6 (38) ✓ |

### Join con `artist_id`: NO reproduce

| País | Medida | Activity | Origin | MusicBrainz |
|---|---|---|---|---|
| FR | streams con etiqueta | 0.0 (76) ✗ | 100.0 (75) ✗ | 100.0 (76) ✗ |
| FR | local entre etiquetados | n/a (50) ✗ | 0.0 (34) ✗ | 0.0 (38) ✗ |
| DE | streams con etiqueta | 40.6 (60) ✗ | 51.4 (62) ✗ | 54.4 (69) ✗ |
| DE | local entre etiquetados | 23.3 (40) ✗ | 17.9 (30) ✗ | 22.5 (33) ✗ |
| BR | streams con etiqueta | 37.0 (41) ✗ | 47.6 (36) ✗ | 48.6 (38) ✗ |
| BR | local entre etiquetados | 0.6 (48) ✗ | 0.5 (37) ✗ | 0.4 (38) ✗ |

**Conclusión (1c): la clave correcta es `item_id`** (evidencia: ids de metadatos fuera del rango de artistas, y solo `item_id` reproduce la Tabla 2). Fijado en `config/data.yaml: metadata_join_key`.

## f) Usuarios por umbral de interacciones (pares únicos user-item, usuarios sin conflicto)

Usuarios válidos: 29,964. Ítems por usuario: mediana 48, media 80.9, mín 1, máx 1870.

| min_interactions | usuarios con ≥ k | % |
|---|---|---|
| 2 | 28,563 | 95.3% |
| 5 | 27,149 | 90.6% |
| 10 | 25,164 | 84.0% |
| 20 | 21,745 | 72.6% |

Config actual `split.min_interactions=None` (null → se usa el mínimo viable 2, necesario para tener ≥1 en train y ≥1 en test). **needs decision**.

