# Verificación del re-ranking por mediana — SQN

Generado por `python -m src.rerank.run --model SQN`. Corte val; 64 usuarios
deterministas del conjunto elegible. Es una prueba funcional y de costo, no la frontera F12.2
ni evidencia de mejora generalizable. N=100 está predeclarado en config/rerank.yaml.

Objetivo exacto en el pool: suma q - lambda * abs(mediana(P(lista))-mediana_historial) / mediana_historial.
q = softmax de logits supervisados **condicional al pool**. Al cambiar N cambia la normalización;
lambda no se interpreta como automáticamente comparable entre N/modelos. El benchmark de tamaños
mide costo, no selecciona N por calidad. La optimalidad no cubre todo el catálogo ni nDCG real.

## Métricas de la prueba

Magnitud (Median abs %ΔMedian) ↓ en porcentaje; signo con referencia 0; nDCG/Recall ↑.
Base y lambda=0 usan idéntico pool: q descendente, logit raw descendente si q empata por
precisión/underflow, y finalmente item_idx ascendente. La completación usa el mismo desempate.
Esto puede diferir de torch.topk histórico en empates exactos, que no se reutiliza como base aquí.

| lambda | nDCG@10 | Recall@10 | Median abs %ΔMedian | Median %ΔMedian |
|---|---|---|---|---|
| base | 0.251335 | 0.0587766 | 52.9761 | -20.0267 |
| 0 | 0.251335 | 0.0587766 | 52.9761 | -20.0267 |
| 0.1 | 0.241797 | 0.057184 | 1.52946 | 0.075413 |

## Costo medido del optimizador

| phase | N | lambda | users | seconds | ms_per_user |
|---|---|---|---|---|---|
| smoke_rerank | 100 | 0 | 64 | 0.00217233 | 0.0339427 |
| smoke_rerank | 100 | 0.1 | 64 | 0.0288412 | 0.450644 |
| optimizer_size_benchmark | 20 | 0.1 | 64 | 0.00791083 | 0.123607 |
| optimizer_size_benchmark | 50 | 0.1 | 64 | 0.0148603 | 0.232193 |
| optimizer_size_benchmark | 100 | 0.1 | 64 | 0.0288203 | 0.450318 |

Generación de candidatos medida aparte: 0.0551586 s. Scores generados desde el checkpoint en esta corrida. Plataforma: macOS-15.3.1-arm64-arm-64bit.
Las mediciones son de este piloto/hardware, no proyecciones garantizadas de la cohorte completa.

## Artefactos y reproducibilidad

`/Users/eayaach/Documents/Decimo-Semestre/RSYS/code/rsys-g10-proyecto/data/processed/runs/rerank_smoke/val/SQN` contiene candidatos con logits/q/popularidad, hash y configuración del checkpoint,
base y listas por lambda, métricas por usuario, detalles del optimizador y benchmark.csv.
La mediana/perfiles/popularidad vienen solo de train. Se excluye todo lo visto antes del corte.
Perfiles indefinidos vuelven a base; pools con menos de K se rechazan para evaluación fija.
Los valores lambda de smoke están fijados en config; no se seleccionan con estas cifras.
