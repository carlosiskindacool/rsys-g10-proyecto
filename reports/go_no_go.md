# Go / No-Go — Deezer para popularity bias en música

_Generado por `src/data/go_no_go.py` (seed=42). Comportamiento calculado solo con train; popularidad base: `interaction_count`. Umbrales de veredicto propios (en el código), no del paper: {'top10_mass': 0.5, 'gini': 0.6, 'min_group_users': 1000, 'sep_ratio': 2.0, 'local_label_cov': 0.5, 'min_local_users': 0.5}_

## 1. Sesgo de popularidad — **GO**

| Medida | Valor |
|---|---|
| Ítems en catálogo / vistos en train | 565,185 / 488,678 (86.5%); unseen 76,507 |
| Masa de train en el top 1% / 10% / 20% de ítems vistos | 38.3% / 70.8% / 80.5% |
| Gini de la popularidad (ítems vistos) | 0.752 |
| Ítems head (50% de la masa) | 11,899 (2.4% de los vistos) |
| Ítems tail (último 20% de masa) | 408,326 (83.6% de los vistos) |
| Ítems vistos con ≤2 usuarios en train | 79.0% |
| interaction_count vs unique_user_count | coinciden en 67.7% de los ítems (difieren por re-escuchas) |

Criterio: top-10% ≥ 50% de la masa y Gini ≥ 0.6. La concentración es fuerte: hay sesgo que medir y mitigar. Limitación: 14% del catálogo no tiene interacciones en train (cola fría, no evaluable en CF).

## 2. Nicho vs. mainstream — **GO**

Usuarios evaluables: 28,563 (min_interactions efectivo = 2). Mainstreaminess = median de la popularidad del historial en train; terciles con desempate por user_idx.

| Grupo | Usuarios | Ítems train (mediana) | Mainstreaminess (mediana) | % de su historial en head | Interacciones test |
|---|---|---|---|---|---|
| niche | 9,521 | 42 | 5.0 | 17.6% | 170,959 |
| middle | 9,521 | 51 | 40.0 | 50.1% | 187,255 |
| mainstream | 9,521 | 34 | 210.0 | 77.9% | 126,983 |

Separación mainstream/niche (cociente de medianas): **42.0×** (umbral 2.0×).
Composición por país de cada grupo: niche: BR 27%, DE 43%, FR 31%; middle: BR 32%, DE 31%, FR 37%; mainstream: BR 40%, DE 26%, FR 34%.
Aviso: si la composición por país es muy desigual, 'nicho/mainstream' queda confundido con país (el catálogo popular difiere por país). Además, los grupos por tercil son relativos, no una definición absoluta de 'nicho'.

## 3. Música local — por fuente

Local = país del ítem == país del usuario, entre pares de train con etiqueta válida (UNKNOWN y UNMAPPED excluidos; UNKNOWN nunca es extranjero). Pares únicos (no streams): las cifras difieren ±3 pts de la Tabla 2, que cuenta streams.

| Fuente | País usuario | Cobertura etiquetada | Local entre etiquetados | Usuarios con ≥1 ítem local | Mediana local por usuario | ρ Spearman(local, mainstreaminess) |
|---|---|---|---|---|---|---|
| origin | FR | 76.8% | 33.2% | 87.6% | 30.0% | +0.14 |
| origin | DE | 64.5% | 28.3% | 79.1% | 22.2% | +0.12 |
| origin | BR | 36.1% | 36.5% | 80.9% | 50.0% | +0.35 |
| active | FR | 76.0% | 47.3% | 90.1% | 44.7% | +0.16 |
| active | DE | 62.3% | 37.8% | 78.0% | 23.8% | +0.13 |
| active | BR | 40.6% | 46.6% | 83.8% | 66.7% | +0.33 |
| musicbrainz | FR | 77.2% | 36.7% | 88.5% | 33.3% | +0.16 |
| musicbrainz | DE | 71.1% | 32.0% | 80.5% | 23.4% | +0.07 |
| musicbrainz | BR | 37.8% | 37.8% | 79.5% | 50.0% | +0.32 |

- **origin: GO CON LIMITACIONES** (peor cobertura entre países: 36.1%; umbral 50%).
- **active: GO CON LIMITACIONES** (peor cobertura entre países: 40.6%; umbral 50%).
- **musicbrainz: GO CON LIMITACIONES** (peor cobertura entre países: 37.8%; umbral 50%).

Limitaciones comunes: BR tiene cobertura baja en las tres fuentes (~36-42% de streams, ver Tabla 2 en `data_quality.md`); las fuentes discrepan entre sí (Activity ≫ Origin en 'local' para FR), así que la conclusión depende de la fuente; ~18.5% de los ítems no aparece en los metadatos; entidades históricas quedan UNMAPPED (needs decision); el país es del *artista* según metadatos externos y no de la canción.

## 4. Audio — **NO-GO**

Los 5 archivos usados solo contienen: `user_id, item_id, artist_id` (interacciones), `user_id, country` y `item_id, country` (metadatos). No hay features de audio, embeddings, géneros ni tags en el dataset. Cualquier enfoque basado en contenido de audio requiere una fuente externa (p. ej. Deezer API / preview + extractor), fuera del alcance de esta capa y sujeta a licencias. Para ítems el único atributo es el país del artista.

## Veredicto global: **GO CON LIMITACIONES**

- Sesgo de popularidad: GO.
- Nicho vs. mainstream: GO.
- Música local: origin GO CON LIMITACIONES; active GO CON LIMITACIONES; musicbrainz GO CON LIMITACIONES.
- Audio: NO-GO (no disponible).

GO global para el núcleo del proyecto (sesgo de popularidad + nicho/mainstream + re-ranking por popularidad), con limitaciones en música local y sin análisis de audio. Decisiones pendientes: ver `needs decision` en `data_quality.md` y `README.md`.

