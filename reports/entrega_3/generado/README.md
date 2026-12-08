# Resultados consolidados del paper (F16)

Generado por `python -m src.report.paper_results`. Solo lee reportes versionados; no entrena, no
infiere y no vuelve a puntuar listas. Validation, 115.779 usuarios, Top-10, semilla 42.

## Verificación de referencias compartidas

SASRec y SQN-B aparecen en varios reportes; deben ser las mismas listas.

| Referencia | Fuentes | Dispersión nDCG | Dispersión mediana abs Δ (pp) | OK |
|---|---|---|---|---|
| SASRec | 6 | 6.24e-06 | 0.0013 | True |
| SQN-B | 6 | 3.71e-05 | 0.0000 | True |

## Tabla principal (global)

| Modelo | Familia | λ | nDCG@10 | Recall@10 | Mediana abs Δ (%) | Mediana Δ (%) | Caída nDCG (%) | Peor caída por tercil (%) | Cumple 5 % |
|---|---|---|---|---|---|---|---|---|---|
| Random | Referencias |  | 0.0008 | 0.0002 | 84.72 | -84.62 | 99.61 | 99.74 | no |
| MostPopular | Referencias |  | 0.0207 | 0.0067 | 1328.33 | +1328.33 | 89.80 | 93.83 | no |
| ItemKNN | Referencias |  | 0.0881 | 0.0566 | 53.90 | +44.78 | 56.60 | 59.65 | no |
| GRU-CE | Referencias |  | 0.1789 | 0.0869 | 62.72 | +40.85 | 11.87 | 16.25 | no |
| SASRec | Referencias |  | 0.2030 | 0.0990 | 54.77 | +12.87 | 0.00 | 0.00 | sí |
| SQN-B | SQN y recompensas |  | 0.2047 | 0.0998 | 55.68 | +15.36 | -0.82 | -0.48 | sí |
| SQN-Bias recortada 15 % | SQN y recompensas |  | 0.2053 | 0.0997 | 57.09 | +20.62 | -1.11 | -0.58 | sí |
| SQN-Bias simétrica 15 % | SQN y recompensas |  | 0.2045 | 0.0995 | 58.75 | +25.00 | -0.74 | -0.48 | sí |
| SQN-Bias recortada, γ = 0 | SQN y recompensas |  | 0.2043 | 0.0995 | 55.28 | +14.50 | -0.64 | -0.34 | sí |
| WeightedCE (recortada) | Controles de canal |  | 0.2027 | 0.0987 | 52.64 | +11.52 | 0.15 | 0.31 | sí |
| SAC-B | Controles de canal |  | 0.2036 | 0.0993 | 56.45 | +18.37 | -0.27 | -0.02 | sí |
| SAC-Bias (recortada) | Controles de canal |  | 0.2033 | 0.0991 | 54.55 | +16.13 | -0.13 | -0.03 | sí |
| SASRec | Con reordenamiento | 0.05 | 0.1954 | 0.0943 | 6.28 | +0.17 | 3.76 | 4.12 | sí |
| WeightedCE | Con reordenamiento | 0.05 | 0.1951 | 0.0940 | 6.35 | +0.15 | 3.89 | 4.40 | sí |
| SQN-B | Con reordenamiento | 0.1 | 0.1947 | 0.0932 | 2.16 | +0.08 | 4.09 | 4.34 | sí |
| SAC-Bias | Con reordenamiento | 0.1 | 0.1936 | 0.0928 | 2.21 | +0.08 | 4.64 | 4.86 | sí |

## Comparaciones pareadas globales (candidato − referencia, IC 95 %)

| Comparación | Δ mediana abs Δ (pp) | Δ nDCG@10 |
|---|---|---|
| SQN-B − SASRec | +0.91 [0.59, 1.22] | +0.0017 [0.0012, 0.0022] |
| GRU-CE − SASRec | +7.95 [7.54, 8.39] | -0.0241 [-0.0248, -0.0234] |
| SQN-Bias recortada − SQN-B | +1.41 [1.11, 1.71] | +0.0006 [0.0002, 0.0010] |
| SQN-Bias simétrica − SQN-B | +3.07 [2.78, 3.40] | -0.0002 [-0.0006, 0.0003] |
| SQN-Bias γ=0 − SQN-B | -0.40 [-0.67, -0.12] | -0.0004 [-0.0007, 0.0000] |
| SQN-Bias γ=0 − SQN-Bias recortada | -1.81 [-2.10, -1.50] | -0.0010 [-0.0014, -0.0005] |
| WeightedCE − SASRec | -2.13 [-2.39, -1.85] | -0.0003 [-0.0007, 0.0001] |
| WeightedCE − SQN-B | -3.03 [-3.33, -2.72] | -0.0020 [-0.0025, -0.0015] |
| WeightedCE − SQN-Bias recortada | -4.45 [-4.74, -4.11] | -0.0026 [-0.0031, -0.0021] |
| SAC-Bias − SASRec | -0.22 [-0.51, 0.10] | +0.0003 [-0.0002, 0.0008] |
| SAC-Bias − SQN-B | -1.13 [-1.39, -0.81] | -0.0014 [-0.0018, -0.0009] |
| SAC-B − SQN-B | +0.77 [0.48, 1.08] | -0.0011 [-0.0015, -0.0007] |
| SASRec + reordenamiento − SASRec (mismo pool) | -48.49 [-48.84, -48.15] | -0.0076 [-0.0079, -0.0074] |
| SQN-B + reordenamiento − SQN-B (mismo pool) | -53.51 [-53.84, -53.14] | -0.0100 [-0.0102, -0.0097] |
| SQN-B + reordenamiento − SASRec | -52.61 [-52.95, -52.27] | -0.0083 [-0.0089, -0.0078] |
| WeightedCE + reordenamiento − WeightedCE (mismo pool) | -46.29 [-46.63, -45.95] | -0.0076 [-0.0079, -0.0073] |
| WeightedCE + reordenamiento − SASRec | -48.42 [-48.77, -48.07] | -0.0079 [-0.0084, -0.0075] |
| SAC-Bias + reordenamiento − SAC-Bias (mismo pool) | -52.34 [-52.67, -52.02] | -0.0097 [-0.0100, -0.0094] |
| SAC-Bias + reordenamiento − SASRec | -52.56 [-52.90, -52.23] | -0.0094 [-0.0100, -0.0089] |
| SQN-Bias γ=0 + reordenamiento − SQN-Bias recortada + reordenamiento | -0.01 [-0.04, 0.02] | -0.0012 [-0.0017, -0.0008] |

Sin cortes por quintil de historial: SAC-B, SAC-Bias (recortada).

## Vacíos conocidos (no los inventa este script)

- Solo validation, una semilla (42). Los IC son bootstrap pareado por usuario: no miden variación entre
  entrenamientos.
- γ = 0 frente a γ = 0,5 (SQN-Bias recortada) se pareó con y sin reordenamiento (reports/f120/README.md);
  tras reordenar, cada uno usa el λ que eligió su propia frontera (ambos λ = 0,1).
- SAC-B y SAC-Bias no tienen cortes por quintil de historial; SAC-B no tiene IC frente a SASRec.
- Sin reordenamiento evaluado para SQN-Bias simétrica ni GRU-CE. SQN-Bias recortada con γ = 0 y γ = 0,5
  reordenados solo entran como comparación pareada entre sí, no en la tabla principal.
- Las diferencias de |Δ_u| son diferencias de medianas, mediana(B) − mediana(A), no medianas de diferencias.
- Cada modelo reordenado se compara con su propia base del mismo pool Top-100 y con las listas originales de
  SASRec (SASRec_eval); el pool de cada modelo es distinto.
