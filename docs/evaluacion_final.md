# Evaluación final reproducible (F4.6 / #117)

La decisión metodológica está en [ADR-010](decisions/ADR-010-reenfoque-cierre.md).
El argumento y los hallazgos se mantienen en [el hilo lógico](hilo_logico_investigacion.md).
Las definiciones siguientes se pueden incorporar al cuerpo principal del paper mediante F17.

## Ejecutar sobre listas guardadas

```bash
.venv/bin/python -m src.report.final_metrics --cut val
# Cuando corresponda evaluar el resultado final, con decisiones ya congeladas:
.venv/bin/python -m src.report.final_metrics --cut test
```

No entrena modelos ni altera las corridas originales. Descubre directorios con `topk.parquet`
y `config.json` bajo `data/processed/runs/temporal/<corte>/`, valida su huella/corte/K y exige
la cohorte completa compartida. Las corridas de cohortes distintas (por ejemplo pilotos) se
enumeran como omitidas: no se toma una intersección silenciosa entre modelos.
Para pedir directorios concretos, usar `--models SASRec_eval SQN_eval` en val. Si falta una
corrida pedida o tiene una cohorte diferente, la ejecución falla explícitamente.

En val también vuelve a puntuar el re-ranking por mediana (F12.2) de cada modelo con frontera:
`reranking_frontier`, `f121/reranking_frontier` y `sac_comparison/reranking_frontier` en `reports/`.
De cada una toma el λ elegido (`*_selection.csv`) y la carpeta de listas (`*.json`, `sources`), y
evalúa `<carpeta>/lambda_<λ>/` como `<modelo>_rerank`, con la misma restricción de calidad y las
mismas comparaciones pareadas frente a SASRec. Verifica que las listas vengan del checkpoint que
registró la frontera. Si una carpeta no existe en este equipo, la configuración queda en
"Corridas omitidas"; pedirla con `--models` hace fallar la ejecución.

El sufijo `_eval` se elimina del nombre visible solo cuando corresponde al nombre del modelo
declarado. No se elige una corrida por sus métricas. Un modelo futuro con listas y metadatos
compatibles se incorpora automáticamente. Los artefactos identifican la fuente exacta y sus hashes.

`--n-boot 20` permite una comprobación breve; el valor final configurado es 1000. El informe y
el manifiesto indican siempre el número realmente utilizado. La semilla y alpha se configuran
en `evaluation.final.bootstrap`, dentro de `config/data.yaml`.

## API activa y compatibilidad

```python
from src.data.loader import load_temporal_dataset
from src.eval import evaluate, aggregate, aggregate_by_group
from src.eval.persist import score_lists
from src.eval.final import FinalScorer, quality_gate
from src.eval.final_statistics import bootstrap_final

d = load_temporal_dataset("val")
per_user = score_lists(recs, users, d)  # evaluation.suite=final en datos temporales
summary = aggregate(per_user)
groups = aggregate_by_group(per_user)

# Reutilizar CSR/perfiles de train al puntuar varios modelos en el mismo corte:
scorer = FinalScorer(d)
per_user_a = scorer.score(recs_a, users)
per_user_b = scorer.score(recs_b, users)
paired = bootstrap_final(per_user_a, per_user_b)  # estadístico(B) - estadístico(A)
checks = quality_gate(per_user_a, per_user_b, max_relative_drop=0.05)
```

Los `evaluate`/`score_lists` temporales usan la suite final configurada. H1 y los generadores
históricos mantienen la suite anterior; `suite="legacy"` permite reproducirla explícitamente.
Las nuevas salidas finales omiten ARP/APLT/Coverage/Gini. Los módulos y reportes históricos
permanecen disponibles para reproducir las entregas anteriores.

## Métricas, agregación y elegibilidad

- `delta_median`: 100 × (mediana de P sobre Top-K − mediana de P sobre historial) / mediana
  histórica. Historial = ítems distintos de train; P = reproducciones de train. Se conserva
  signo y se informa mediana, p25 y p75. Referencia cero; unidad porcentaje relativo al perfil.
- `abs_delta_median`: valor absoluto por usuario, antes de agregar. Su mediana es la medida
  principal de magnitud: menor es mejor. No es el absoluto de la mediana con signo.
- `ndcg` y `recall`: valores por usuario; se agregan como media entre usuarios elegibles.
  Mayor es mejor, rango [0,1]. Sin relevantes, son indefinidos; se cuentan esos usuarios.
- `ndcg_<región>`: DCG de aciertos de la región en sus posiciones originales del Top-K completo;
  IDCG con min(K, número de relevantes de esa región) aciertos ideales. Media entre usuarios
  con relevantes de la región. Mayor es mejor; no compactar la lista por región.
- `hits_<región>` y `relevant_<región>`: conteos por usuario. Recall micro regional se obtiene
  dividiendo la suma de aciertos por la suma de relevantes; mayor es mejor. No se promedian
  recalls individuales. Un denominador total cero es indefinido.
- Un perfil con mediana cero/no finita deja el desajuste indefinido. Se excluye solo de los
  agregados de desajuste y se cuenta. `unseen` aporta a calidad global y a la mediana de lista;
  sus aciertos/relevantes se cuentan separados de tail.
- Listas cortas, duplicadas, con índices inválidos o con canciones ya escuchadas antes del
  corte generan error; no se rellenan ni se ocultan. Los archivos guardados requieren rangos
  completos y consecutivos 1..K por usuario.

Los terciles de usuario y quintiles de historial se toman de la población de perfiles de train.
El desempate para quintiles es por user_idx; reducir o reordenar la cohorte evaluada no cambia
el quintil de un usuario. Se muestran global, grupo y grupo × quintil, con tamaño/elegibilidad.
Los grupos de usuario y las regiones de ítems representan ejes diferentes del análisis.

## Intervalos y comparación

`bootstrap_final(a)` calcula intervalos de un modelo. `bootstrap_final(a,b)` exige usuarios
idénticos, alinea por user_idx y usa los mismos sorteos para ambos. Comprueba que perfiles,
estratos y denominadores regionales coincidan. Cada remuestreo recalcula medias, medianas y
cocientes, excluyendo observaciones indefinidas para la métrica correspondiente. Para mediana
se obtiene mediana(B) − mediana(A), no mediana(B−A). Las réplicas bootstrap indefinidas se
cuentan y no se convierten en cero. Los intervalos son percentiles según alpha.

El reporte incluye intervalos de las medidas por ámbito y comparaciones pareadas frente a
SASRec: todas las medidas globales y las medidas centrales por grupo/quintil. Esta incertidumbre
es entre usuarios; F15 estudia por separado la variación entre semillas de entrenamiento.

`quality_gate` verifica caída relativa de nDCG de hasta 5% global y en los tres grupos.
Un grupo sin usuarios elegibles o una referencia cero deja la restricción indefinida y no
aprobada. La selección usa solo validation. En test, el chequeo es descriptivo y no cambia
configuraciones. La tolerancia es práctica, no una prueba estadística de no inferioridad.

## Artefactos

- `reports/final_metrics_<corte>.md`: definiciones, tablas, intervalos, restricciones y omisiones.
- `data/processed/runs/final_metrics/<corte>/<modelo>/per_user.parquet`: métricas y conteos
  por usuario con grupo, largo de historial y quintil fijo.
- `estimates.csv`: todas las medidas, tamaños y elegibilidad por modelo/ámbito/estrato.
- `intervals.csv`: intervalos, estadístico, seed, alpha y número de réplicas válidas/indefinidas.
- `paired_comparisons.csv`: candidato − referencia sobre la cohorte común, con intervalos.
- `quality_checks.csv`: las cuatro restricciones de calidad por modelo.
- `manifest.json`: configuración, corte, huella del split/cohorte y hashes SHA-256 de las listas
  y configuraciones originales, incluida la comprobación de compatibilidad con métricas antiguas.

Al reevaluar, nDCG/Recall y delta con signo se comparan numéricamente con los valores persistidos
anteriores cuando existen. Una discrepancia detiene el reporte. La suite final agrega medidas
y modifica las salidas actuales; no reescribe cifras históricas a mano.
