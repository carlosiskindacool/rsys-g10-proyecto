# Verificación del re-ranking por mediana — SASRec

Generado por `python -m src.rerank.run --model SASRec`. Corte val; 64 usuarios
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
| base | 0.272784 | 0.0612487 | 51.3054 | -18.2489 |
| 0 | 0.272784 | 0.0612487 | 51.3054 | -18.2489 |
| 0.1 | 0.247626 | 0.056948 | 1.16809 | -0.0457067 |

## Costo medido del optimizador

| phase | N | lambda | users | seconds | ms_per_user |
|---|---|---|---|---|---|
| smoke_rerank | 100 | 0 | 64 | 0.002263 | 0.0353594 |
| smoke_rerank | 100 | 0.1 | 64 | 0.0295455 | 0.461649 |
| optimizer_size_benchmark | 20 | 0.1 | 64 | 0.00813225 | 0.127066 |
| optimizer_size_benchmark | 50 | 0.1 | 64 | 0.0150249 | 0.234764 |
| optimizer_size_benchmark | 100 | 0.1 | 64 | 0.028133 | 0.439578 |

Generación de candidatos medida aparte: 0.0491957 s. Scores generados desde el checkpoint en esta corrida. Plataforma: macOS-15.3.1-arm64-arm-64bit.
Las mediciones son de este piloto/hardware, no proyecciones garantizadas de la cohorte completa.

## Artefactos y reproducibilidad

`/Users/eayaach/Documents/Decimo-Semestre/RSYS/code/rsys-g10-proyecto/data/processed/runs/rerank_smoke/val/SASRec` contiene candidatos con logits/q/popularidad, hash y configuración del checkpoint,
base y listas por lambda, métricas por usuario, detalles del optimizador y benchmark.csv.
La mediana/perfiles/popularidad vienen solo de train. Se excluye todo lo visto antes del corte.
Perfiles indefinidos vuelven a base; pools con menos de K se rechazan para evaluación fija.
Los valores lambda de smoke están fijados en config; no se seleccionan con estas cifras.
