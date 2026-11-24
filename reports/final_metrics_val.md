# Suite final de evaluación — val

Generado por `python -m src.report.final_metrics --cut val --n-boot 1000`. 115,779 usuarios comunes; 1000 remuestreos por usuario, seed 0. Popularidad, perfiles y quintiles solo con train.

## Definiciones y lectura

Para cada usuario, Δ = 100 × (mediana de popularidad recomendada − mediana del historial) / mediana del historial. Historial: ítems distintos de train; P(i): reproducciones totales de train. La magnitud principal es mediana(|Δ|) ↓, tomando valor absoluto antes de agregar. La mediana y p25/p75 con signo tienen referencia 0: positivo significa más popular que el historial.

nDCG/Recall ↑ miden relevancia observada. nDCG regional conserva posiciones del Top-10 completo y normaliza con los relevantes de esa región; excluye usuarios sin relevantes allí. Recall micro regional es suma de aciertos / suma de relevantes, recalculada como cociente en cada bootstrap. Head/middle/tail son regiones de ítems; niche/middle/mainstream son grupos de usuarios.

Δ está en porcentaje respecto al historial; diferencias entre porcentajes se expresan en puntos porcentuales (pp). nDCG/Recall están en [0,1]. Los intervalos son percentiles bootstrap sobre usuarios, con réplicas indefinidas contadas; no miden variación entre semillas de entrenamiento. Definiciones completas: [ADR-010](../docs/decisions/ADR-010-reenfoque-cierre.md).

## Global

| model | stratum | usuarios | quality_eligible | delta_eligible | nDCG@10 ↑ | Recall@10 ↑ | Mediana abs Δ (%) ↓ | Mediana Δ (%) [objetivo 0] | p25 Δ (%) | p75 Δ (%) | IC nDCG | IC magnitud Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ItemKNN | all | 115779 | 115779 | 115779 | 0.0881 | 0.0566 | 53.9045 | 44.7788 | -6.3538 | 138.9362 | [0.0870, 0.0891] | [53.4249, 54.4142] |
| ItemKNN_k50 | all | 115779 | 115779 | 115779 | 0.0854 | 0.0562 | 47.3518 | 31.1836 | -13.5818 | 111.7780 | [0.0844, 0.0865] | [47.0095, 47.7103] |
| MostPopular | all | 115779 | 115779 | 115779 | 0.0207 | 0.0067 | 1328.3296 | 1328.3296 | 935.6532 | 1935.1502 | [0.0203, 0.0211] | [1323.2298, 1333.6525] |
| Random | all | 115779 | 115779 | 115779 | 0.0008 | 0.0002 | 84.7242 | -84.6167 | -91.3782 | -73.1397 | [0.0007, 0.0008] | [84.6212, 84.8087] |
| SASRec | all | 115779 | 115779 | 115779 | 0.2030 | 0.0990 | 54.7699 | 12.8737 | -36.2686 | 99.8847 | [0.2015, 0.2044] | [54.4332, 55.1108] |
| SQN | all | 115779 | 115779 | 115779 | 0.2047 | 0.0998 | 55.6772 | 15.3573 | -35.0020 | 104.3922 | [0.2031, 0.2061] | [55.3046, 56.0006] |

## Por grupo de usuario

| model | stratum | usuarios | quality_eligible | delta_eligible | nDCG@10 ↑ | Recall@10 ↑ | Mediana abs Δ (%) ↓ | Mediana Δ (%) [objetivo 0] | p25 Δ (%) | p75 Δ (%) | IC nDCG | IC magnitud Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ItemKNN | niche | 38593 | 38593 | 38593 | 0.0949 | 0.0652 | 48.4753 | 35.1505 | -11.3239 | 132.7485 | [0.0930, 0.0967] | [47.7427, 49.2095] |
| ItemKNN | middle | 38593 | 38593 | 38593 | 0.0850 | 0.0419 | 56.9915 | 49.1189 | -3.9484 | 159.8401 | [0.0834, 0.0868] | [56.0644, 57.7907] |
| ItemKNN | mainstream | 38593 | 38593 | 38593 | 0.0842 | 0.0625 | 56.7615 | 49.9029 | -3.2317 | 128.7576 | [0.0825, 0.0859] | [55.8962, 57.5331] |
| ItemKNN_k50 | niche | 38593 | 38593 | 38593 | 0.0922 | 0.0652 | 47.1992 | 30.6798 | -14.8138 | 120.9352 | [0.0904, 0.0940] | [46.5851, 47.8873] |
| ItemKNN_k50 | middle | 38593 | 38593 | 38593 | 0.0828 | 0.0417 | 48.7933 | 34.1484 | -11.8916 | 124.1680 | [0.0811, 0.0844] | [48.2535, 49.4955] |
| ItemKNN_k50 | mainstream | 38593 | 38593 | 38593 | 0.0813 | 0.0618 | 46.1580 | 28.9932 | -14.1893 | 97.8939 | [0.0796, 0.0830] | [45.5960, 46.7010] |
| MostPopular | niche | 38593 | 38593 | 38593 | 0.0126 | 0.0032 | 2322.3112 | 2322.3112 | 1935.2041 | 3055.0172 | [0.0121, 0.0131] | [2314.7231, 2333.6592] |
| MostPopular | middle | 38593 | 38593 | 38593 | 0.0237 | 0.0055 | 1330.5615 | 1330.5615 | 1191.6450 | 1494.7744 | [0.0230, 0.0243] | [1327.1414, 1333.7172] |
| MostPopular | mainstream | 38593 | 38593 | 38593 | 0.0258 | 0.0115 | 798.9768 | 798.9768 | 610.5252 | 943.5564 | [0.0251, 0.0265] | [796.1262, 801.3332] |
| Random | niche | 38593 | 38593 | 38593 | 0.0009 | 0.0001 | 72.9912 | -72.4462 | -83.3363 | -54.6879 | [0.0008, 0.0010] | [72.7618, 73.2664] |
| Random | middle | 38593 | 38593 | 38593 | 0.0009 | 0.0002 | 84.6519 | -84.6519 | -90.5266 | -76.3223 | [0.0008, 0.0010] | [84.5287, 84.7819] |
| Random | mainstream | 38593 | 38593 | 38593 | 0.0005 | 0.0002 | 90.8297 | -90.8297 | -94.5641 | -85.5467 | [0.0004, 0.0006] | [90.7515, 90.9222] |
| SASRec | niche | 38593 | 38593 | 38593 | 0.2041 | 0.0996 | 56.5136 | 13.7528 | -36.3951 | 107.9858 | [0.2017, 0.2066] | [55.8293, 57.2685] |
| SASRec | middle | 38593 | 38593 | 38593 | 0.2106 | 0.0809 | 54.9795 | 11.8554 | -37.6975 | 103.6266 | [0.2081, 0.2133] | [54.4807, 55.5830] |
| SASRec | mainstream | 38593 | 38593 | 38593 | 0.1943 | 0.1167 | 53.0196 | 13.2433 | -34.5630 | 91.4048 | [0.1916, 0.1970] | [52.4831, 53.6793] |
| SQN | niche | 38593 | 38593 | 38593 | 0.2061 | 0.1006 | 57.7959 | 16.8627 | -34.3397 | 117.2283 | [0.2037, 0.2088] | [57.1547, 58.6608] |
| SQN | middle | 38593 | 38593 | 38593 | 0.2126 | 0.0814 | 55.7957 | 13.8646 | -36.8912 | 106.6941 | [0.2101, 0.2153] | [55.1536, 56.3863] |
| SQN | mainstream | 38593 | 38593 | 38593 | 0.1952 | 0.1175 | 53.4191 | 15.3457 | -33.7164 | 93.7728 | [0.1926, 0.1979] | [52.8033, 54.0957] |

## Por grupo × quintil fijo de historial

| model | stratum | usuarios | quality_eligible | delta_eligible | nDCG@10 ↑ | Recall@10 ↑ | Mediana abs Δ (%) ↓ | Mediana Δ (%) [objetivo 0] | p25 Δ (%) | p75 Δ (%) | IC nDCG | IC magnitud Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ItemKNN | niche/Q1 | 9322 | 9322 | 9322 | 0.1183 | 0.1682 | 37.0780 | 16.5960 | -18.1165 | 79.2302 | [0.1132, 0.1234] | [36.1144, 37.8540] |
| ItemKNN | middle/Q1 | 5012 | 5012 | 5012 | 0.1000 | 0.1389 | 37.6059 | 10.0665 | -23.6729 | 73.1926 | [0.0940, 0.1066] | [36.3619, 39.1139] |
| ItemKNN | mainstream/Q1 | 8822 | 8822 | 8822 | 0.1024 | 0.1398 | 39.3667 | 15.2676 | -20.2284 | 71.7466 | [0.0978, 0.1072] | [38.4409, 40.4055] |
| ItemKNN | niche/Q2 | 6910 | 6910 | 6910 | 0.0758 | 0.0762 | 38.6265 | 14.5512 | -20.2706 | 80.3516 | [0.0723, 0.0797] | [37.5629, 39.7824] |
| ItemKNN | middle/Q2 | 6568 | 6568 | 6568 | 0.0636 | 0.0626 | 44.8934 | 26.7914 | -14.3603 | 120.7461 | [0.0603, 0.0672] | [43.1433, 46.1794] |
| ItemKNN | mainstream/Q2 | 9678 | 9678 | 9678 | 0.0680 | 0.0676 | 51.7147 | 41.8170 | -6.0741 | 112.3160 | [0.0651, 0.0710] | [50.1515, 53.3221] |
| ItemKNN | niche/Q3 | 5812 | 5812 | 5812 | 0.0751 | 0.0372 | 45.4461 | 25.1494 | -17.1377 | 119.1828 | [0.0714, 0.0787] | [44.0208, 46.8862] |
| ItemKNN | middle/Q3 | 7778 | 7778 | 7778 | 0.0660 | 0.0321 | 53.0159 | 42.4092 | -6.9809 | 142.8466 | [0.0630, 0.0692] | [51.3270, 54.9218] |
| ItemKNN | mainstream/Q3 | 9566 | 9566 | 9566 | 0.0707 | 0.0356 | 67.5370 | 65.3006 | 5.5699 | 142.0607 | [0.0679, 0.0736] | [65.4590, 69.8702] |
| ItemKNN | niche/Q4 | 6674 | 6674 | 6674 | 0.0932 | 0.0201 | 52.2579 | 41.0444 | -10.0167 | 141.1150 | [0.0889, 0.0973] | [50.4503, 53.9705] |
| ItemKNN | middle/Q4 | 9103 | 9103 | 9103 | 0.0902 | 0.0191 | 63.7091 | 59.9680 | 2.7705 | 169.3489 | [0.0869, 0.0936] | [61.4726, 65.8296] |
| ItemKNN | mainstream/Q4 | 7379 | 7379 | 7379 | 0.0940 | 0.0207 | 80.5190 | 80.4154 | 13.2372 | 161.9497 | [0.0904, 0.0978] | [77.4768, 83.8028] |
| ItemKNN | niche/Q5 | 9875 | 9875 | 9875 | 0.0991 | 0.0074 | 90.6530 | 90.6530 | 19.1769 | 220.8757 | [0.0956, 0.1027] | [86.6992, 93.7447] |
| ItemKNN | middle/Q5 | 10132 | 10132 | 10132 | 0.1015 | 0.0087 | 90.1561 | 90.1561 | 20.9581 | 213.2534 | [0.0984, 0.1047] | [86.1738, 93.8279] |
| ItemKNN | mainstream/Q5 | 3148 | 3148 | 3148 | 0.1012 | 0.0101 | 100.6379 | 100.6379 | 26.5441 | 180.9913 | [0.0958, 0.1066] | [94.7002, 104.3475] |
| ItemKNN_k50 | niche/Q1 | 9322 | 9322 | 9322 | 0.1189 | 0.1683 | 36.6177 | 11.4793 | -22.0109 | 73.3086 | [0.1137, 0.1239] | [35.6600, 37.5003] |
| ItemKNN_k50 | middle/Q1 | 5012 | 5012 | 5012 | 0.0986 | 0.1368 | 37.2703 | 5.0757 | -26.9026 | 65.7036 | [0.0925, 0.1052] | [35.9711, 38.6950] |
| ItemKNN_k50 | mainstream/Q1 | 8822 | 8822 | 8822 | 0.1028 | 0.1408 | 37.4458 | 5.3724 | -27.4627 | 58.3253 | [0.0980, 0.1075] | [36.4861, 38.3328] |
| ItemKNN_k50 | niche/Q2 | 6910 | 6910 | 6910 | 0.0756 | 0.0762 | 38.3775 | 9.0853 | -24.3490 | 71.7795 | [0.0722, 0.0794] | [37.0816, 39.5979] |
| ItemKNN_k50 | middle/Q2 | 6568 | 6568 | 6568 | 0.0646 | 0.0636 | 41.3698 | 15.1948 | -21.7012 | 93.2714 | [0.0611, 0.0683] | [40.1481, 42.5194] |
| ItemKNN_k50 | mainstream/Q2 | 9678 | 9678 | 9678 | 0.0666 | 0.0664 | 43.8362 | 24.2661 | -16.7558 | 90.4927 | [0.0636, 0.0698] | [42.6868, 45.0849] |
| ItemKNN_k50 | niche/Q3 | 5812 | 5812 | 5812 | 0.0754 | 0.0379 | 45.5885 | 22.1289 | -20.4272 | 107.6558 | [0.0717, 0.0791] | [43.9099, 46.8413] |
| ItemKNN_k50 | middle/Q3 | 7778 | 7778 | 7778 | 0.0666 | 0.0323 | 47.5422 | 29.3046 | -15.0470 | 121.1222 | [0.0635, 0.0697] | [45.9044, 48.8125] |
| ItemKNN_k50 | mainstream/Q3 | 9566 | 9566 | 9566 | 0.0680 | 0.0340 | 51.1896 | 39.5606 | -9.0342 | 108.0942 | [0.0652, 0.0709] | [49.8912, 52.5879] |
| ItemKNN_k50 | niche/Q4 | 6674 | 6674 | 6674 | 0.0894 | 0.0197 | 52.0443 | 38.6363 | -11.1789 | 134.0185 | [0.0854, 0.0934] | [50.4155, 53.9198] |
| ItemKNN_k50 | middle/Q4 | 9103 | 9103 | 9103 | 0.0884 | 0.0187 | 51.8163 | 42.8910 | -6.6585 | 134.8322 | [0.0848, 0.0917] | [50.5065, 53.3503] |
| ItemKNN_k50 | mainstream/Q4 | 7379 | 7379 | 7379 | 0.0887 | 0.0197 | 54.9943 | 47.3288 | -1.9571 | 118.4991 | [0.0854, 0.0923] | [52.9783, 57.2615] |
| ItemKNN_k50 | niche/Q5 | 9875 | 9875 | 9875 | 0.0905 | 0.0069 | 78.7876 | 78.6137 | 16.1031 | 189.0485 | [0.0872, 0.0939] | [75.6494, 81.6075] |
| ItemKNN_k50 | middle/Q5 | 10132 | 10132 | 10132 | 0.0940 | 0.0082 | 64.1323 | 62.0074 | 8.4782 | 154.0544 | [0.0907, 0.0974] | [62.1006, 66.1140] |
| ItemKNN_k50 | mainstream/Q5 | 3148 | 3148 | 3148 | 0.0893 | 0.0091 | 56.0201 | 53.3262 | 3.9687 | 122.6546 | [0.0836, 0.0945] | [53.8104, 59.6577] |
| MostPopular | niche/Q1 | 9322 | 9322 | 9322 | 0.0020 | 0.0037 | 2885.5197 | 2885.5197 | 2193.2917 | 4303.7964 | [0.0015, 0.0025] | [2853.0524, 2926.7384] |
| MostPopular | middle/Q1 | 5012 | 5012 | 5012 | 0.0033 | 0.0050 | 1387.3708 | 1387.3708 | 1239.1485 | 1545.4819 | [0.0024, 0.0043] | [1379.8179, 1395.3310] |
| MostPopular | mainstream/Q1 | 8822 | 8822 | 8822 | 0.0088 | 0.0137 | 664.5403 | 664.5403 | 447.3225 | 886.0364 | [0.0077, 0.0099] | [654.7476, 673.1120] |
| MostPopular | niche/Q2 | 6910 | 6910 | 6910 | 0.0039 | 0.0038 | 2449.1892 | 2449.1892 | 2008.7275 | 3247.4960 | [0.0033, 0.0046] | [2423.8806, 2474.8825] |
| MostPopular | middle/Q2 | 6568 | 6568 | 6568 | 0.0074 | 0.0071 | 1357.5681 | 1357.5681 | 1221.0682 | 1522.1917 | [0.0065, 0.0083] | [1352.1199, 1364.8063] |
| MostPopular | mainstream/Q2 | 9678 | 9678 | 9678 | 0.0129 | 0.0126 | 764.2972 | 764.2972 | 573.4536 | 933.8443 | [0.0120, 0.0138] | [756.1721, 772.3915] |
| MostPopular | niche/Q3 | 5812 | 5812 | 5812 | 0.0080 | 0.0039 | 2274.6497 | 2274.6497 | 1934.0569 | 2888.9740 | [0.0072, 0.0089] | [2255.6881, 2298.0030] |
| MostPopular | middle/Q3 | 7778 | 7778 | 7778 | 0.0135 | 0.0064 | 1342.6963 | 1342.6963 | 1210.3458 | 1504.2009 | [0.0126, 0.0146] | [1335.2001, 1349.2029] |
| MostPopular | mainstream/Q3 | 9566 | 9566 | 9566 | 0.0245 | 0.0115 | 819.3210 | 819.3210 | 653.1161 | 956.5328 | [0.0234, 0.0258] | [814.0753, 824.5696] |
| MostPopular | niche/Q4 | 6674 | 6674 | 6674 | 0.0134 | 0.0029 | 2173.9608 | 2173.9608 | 1892.3378 | 2685.4391 | [0.0123, 0.0144] | [2154.3491, 2188.8985] |
| MostPopular | middle/Q4 | 9103 | 9103 | 9103 | 0.0264 | 0.0055 | 1324.9314 | 1324.9314 | 1191.6656 | 1486.9906 | [0.0250, 0.0277] | [1320.2477, 1332.5057] |
| MostPopular | mainstream/Q4 | 7379 | 7379 | 7379 | 0.0445 | 0.0093 | 861.1055 | 861.1055 | 731.0720 | 969.4919 | [0.0426, 0.0464] | [856.2776, 866.6314] |
| MostPopular | niche/Q5 | 9875 | 9875 | 9875 | 0.0310 | 0.0021 | 2083.5209 | 2083.5209 | 1803.9350 | 2543.6305 | [0.0296, 0.0325] | [2070.2740, 2095.3238] |
| MostPopular | middle/Q5 | 10132 | 10132 | 10132 | 0.0497 | 0.0040 | 1279.5278 | 1279.5278 | 1127.5668 | 1438.2105 | [0.0480, 0.0515] | [1274.0931, 1285.0357] |
| MostPopular | mainstream/Q5 | 3148 | 3148 | 3148 | 0.0728 | 0.0070 | 849.4749 | 849.4749 | 743.8865 | 949.3859 | [0.0694, 0.0766] | [844.0533, 855.9759] |
| Random | niche/Q1 | 9322 | 9322 | 9322 | 0.0000 | 0.0000 | 68.4230 | -66.0458 | -80.1355 | -41.3402 | [0.0000, 0.0000] | [67.6928, 69.0579] |
| Random | middle/Q1 | 5012 | 5012 | 5012 | 0.0001 | 0.0001 | 84.5192 | -84.5192 | -90.3815 | -75.6709 | [0.0000, 0.0002] | [84.1667, 84.9483] |
| Random | mainstream/Q1 | 8822 | 8822 | 8822 | 0.0002 | 0.0002 | 92.4118 | -92.4118 | -95.6401 | -87.4072 | [0.0000, 0.0003] | [92.2501, 92.5460] |
| Random | niche/Q2 | 6910 | 6910 | 6910 | 0.0001 | 0.0001 | 71.8532 | -71.2173 | -82.7703 | -53.1408 | [0.0000, 0.0002] | [71.1533, 72.4029] |
| Random | middle/Q2 | 6568 | 6568 | 6568 | 0.0002 | 0.0002 | 84.6016 | -84.6016 | -90.2258 | -75.9511 | [0.0001, 0.0004] | [84.3047, 84.8940] |
| Random | mainstream/Q2 | 9678 | 9678 | 9678 | 0.0001 | 0.0002 | 91.1018 | -91.1018 | -94.7032 | -86.0589 | [0.0001, 0.0002] | [90.9411, 91.2903] |
| Random | niche/Q3 | 5812 | 5812 | 5812 | 0.0002 | 0.0001 | 73.0547 | -72.7913 | -83.3724 | -56.7980 | [0.0001, 0.0003] | [72.5270, 73.8140] |
| Random | middle/Q3 | 7778 | 7778 | 7778 | 0.0003 | 0.0002 | 84.6938 | -84.6938 | -90.6340 | -76.2088 | [0.0002, 0.0004] | [84.3975, 84.9508] |
| Random | mainstream/Q3 | 9566 | 9566 | 9566 | 0.0003 | 0.0002 | 90.3410 | -90.3410 | -94.1330 | -85.0590 | [0.0002, 0.0004] | [90.1721, 90.5560] |
| Random | niche/Q4 | 6674 | 6674 | 6674 | 0.0007 | 0.0002 | 74.7781 | -74.7294 | -84.5082 | -59.9781 | [0.0005, 0.0009] | [74.2269, 75.2542] |
| Random | middle/Q4 | 9103 | 9103 | 9103 | 0.0009 | 0.0002 | 84.6720 | -84.6720 | -90.6208 | -76.6019 | [0.0007, 0.0011] | [84.4156, 84.9316] |
| Random | mainstream/Q4 | 7379 | 7379 | 7379 | 0.0010 | 0.0002 | 89.8868 | -89.8868 | -93.8590 | -84.2037 | [0.0008, 0.0013] | [89.6782, 90.0752] |
| Random | niche/Q5 | 9875 | 9875 | 9875 | 0.0028 | 0.0002 | 75.6638 | -75.5893 | -85.2327 | -61.7232 | [0.0024, 0.0031] | [75.1769, 76.0329] |
| Random | middle/Q5 | 10132 | 10132 | 10132 | 0.0022 | 0.0002 | 84.7232 | -84.7232 | -90.5934 | -76.6123 | [0.0020, 0.0026] | [84.4846, 84.9799] |
| Random | mainstream/Q5 | 3148 | 3148 | 3148 | 0.0017 | 0.0002 | 89.3253 | -89.3253 | -93.2640 | -83.3645 | [0.0012, 0.0023] | [88.9718, 89.6351] |
| SASRec | niche/Q1 | 9322 | 9322 | 9322 | 0.1712 | 0.2163 | 53.2032 | 40.3613 | -10.5697 | 146.7006 | [0.1649, 0.1774] | [51.6012, 54.9474] |
| SASRec | middle/Q1 | 5012 | 5012 | 5012 | 0.1729 | 0.2071 | 51.9480 | 26.5516 | -21.5877 | 125.9471 | [0.1643, 0.1812] | [50.4891, 53.4675] |
| SASRec | mainstream/Q1 | 8822 | 8822 | 8822 | 0.1741 | 0.2118 | 48.7174 | 15.2625 | -29.9871 | 80.4486 | [0.1679, 0.1802] | [47.4066, 49.8790] |
| SASRec | niche/Q2 | 6910 | 6910 | 6910 | 0.1507 | 0.1317 | 54.1461 | 31.8311 | -21.5914 | 141.5822 | [0.1456, 0.1563] | [52.2818, 55.5305] |
| SASRec | middle/Q2 | 6568 | 6568 | 6568 | 0.1561 | 0.1324 | 54.7054 | 25.0689 | -28.2691 | 128.4778 | [0.1507, 0.1617] | [52.9813, 56.1977] |
| SASRec | mainstream/Q2 | 9678 | 9678 | 9678 | 0.1650 | 0.1453 | 54.7972 | 18.9703 | -30.8438 | 98.7963 | [0.1605, 0.1693] | [53.5546, 56.1488] |
| SASRec | niche/Q3 | 5812 | 5812 | 5812 | 0.1836 | 0.0795 | 53.0997 | 19.3553 | -30.5177 | 117.9056 | [0.1779, 0.1894] | [51.5832, 54.7610] |
| SASRec | middle/Q3 | 7778 | 7778 | 7778 | 0.1856 | 0.0788 | 55.3801 | 21.5034 | -30.8471 | 120.2861 | [0.1807, 0.1907] | [54.1359, 56.7574] |
| SASRec | mainstream/Q3 | 9566 | 9566 | 9566 | 0.1909 | 0.0854 | 53.8125 | 15.2450 | -33.8241 | 99.6623 | [0.1864, 0.1955] | [52.6660, 54.8165] |
| SASRec | niche/Q4 | 6674 | 6674 | 6674 | 0.2397 | 0.0438 | 56.3689 | 10.5783 | -38.1126 | 103.5566 | [0.2340, 0.2457] | [54.8430, 57.9092] |
| SASRec | middle/Q4 | 9103 | 9103 | 9103 | 0.2425 | 0.0446 | 53.2459 | 10.8330 | -36.5935 | 101.3528 | [0.2374, 0.2474] | [52.2486, 54.4921] |
| SASRec | mainstream/Q4 | 7379 | 7379 | 7379 | 0.2345 | 0.0459 | 54.4774 | 7.5750 | -40.3258 | 91.9500 | [0.2287, 0.2402] | [53.3782, 55.7325] |
| SASRec | niche/Q5 | 9875 | 9875 | 9875 | 0.2604 | 0.0164 | 62.2944 | -26.3331 | -67.0542 | 43.8947 | [0.2553, 0.2654] | [61.1994, 63.2567] |
| SASRec | middle/Q5 | 10132 | 10132 | 10132 | 0.2552 | 0.0192 | 57.5706 | -11.3002 | -55.0095 | 66.0349 | [0.2503, 0.2601] | [56.5490, 58.6717] |
| SASRec | mainstream/Q5 | 3148 | 3148 | 3148 | 0.2572 | 0.0231 | 54.2851 | -1.7087 | -46.9541 | 74.2057 | [0.2481, 0.2657] | [52.5225, 56.2982] |
| SQN | niche/Q1 | 9322 | 9322 | 9322 | 0.1736 | 0.2172 | 56.6256 | 45.3488 | -8.4372 | 161.3219 | [0.1670, 0.1798] | [54.6788, 58.3406] |
| SQN | middle/Q1 | 5012 | 5012 | 5012 | 0.1738 | 0.2063 | 53.2842 | 27.5908 | -20.5849 | 126.3488 | [0.1651, 0.1824] | [51.7122, 54.9369] |
| SQN | mainstream/Q1 | 8822 | 8822 | 8822 | 0.1744 | 0.2129 | 48.8386 | 15.6940 | -29.8826 | 81.8049 | [0.1683, 0.1803] | [47.7041, 49.9174] |
| SQN | niche/Q2 | 6910 | 6910 | 6910 | 0.1531 | 0.1339 | 56.2486 | 35.6437 | -19.4704 | 144.4590 | [0.1479, 0.1586] | [54.3573, 57.7457] |
| SQN | middle/Q2 | 6568 | 6568 | 6568 | 0.1581 | 0.1342 | 55.0293 | 24.1964 | -26.8690 | 128.2236 | [0.1526, 0.1639] | [53.4777, 56.6742] |
| SQN | mainstream/Q2 | 9678 | 9678 | 9678 | 0.1658 | 0.1460 | 55.1175 | 21.4062 | -30.0402 | 100.4382 | [0.1612, 0.1701] | [53.8774, 56.4436] |
| SQN | niche/Q3 | 5812 | 5812 | 5812 | 0.1866 | 0.0814 | 54.3546 | 22.9379 | -28.8002 | 121.6466 | [0.1805, 0.1922] | [52.6243, 55.6589] |
| SQN | middle/Q3 | 7778 | 7778 | 7778 | 0.1869 | 0.0794 | 55.7591 | 22.9480 | -30.7958 | 122.1575 | [0.1819, 0.1920] | [54.5825, 56.9804] |
| SQN | mainstream/Q3 | 9566 | 9566 | 9566 | 0.1926 | 0.0864 | 54.8320 | 17.6082 | -32.5800 | 101.7658 | [0.1880, 0.1974] | [53.3999, 56.0814] |
| SQN | niche/Q4 | 6674 | 6674 | 6674 | 0.2398 | 0.0440 | 57.5781 | 13.7940 | -37.3170 | 112.2580 | [0.2340, 0.2457] | [56.1781, 59.2404] |
| SQN | middle/Q4 | 9103 | 9103 | 9103 | 0.2452 | 0.0451 | 54.3202 | 13.0212 | -35.5108 | 105.6977 | [0.2400, 0.2502] | [53.0376, 55.3604] |
| SQN | mainstream/Q4 | 7379 | 7379 | 7379 | 0.2351 | 0.0463 | 54.1237 | 9.6132 | -38.9534 | 91.5048 | [0.2295, 0.2409] | [52.7158, 55.6056] |
| SQN | niche/Q5 | 9875 | 9875 | 9875 | 0.2627 | 0.0166 | 62.1421 | -23.5836 | -64.7613 | 52.0760 | [0.2578, 0.2679] | [60.9444, 63.2635] |
| SQN | middle/Q5 | 10132 | 10132 | 10132 | 0.2577 | 0.0194 | 58.4517 | -9.2511 | -53.9689 | 73.8246 | [0.2527, 0.2628] | [57.5061, 59.6367] |
| SQN | mainstream/Q5 | 3148 | 3148 | 3148 | 0.2588 | 0.0234 | 56.6463 | -0.2750 | -46.5478 | 83.8048 | [0.2498, 0.2672] | [54.6592, 58.3628] |

## Calidad por región de ítems

| model | region | nDCG ↑ | Recall micro ↑ | eligible_users | relevants |
|---|---|---|---|---|---|
| ItemKNN | head | 0.0679 | 0.0291 | 105208 | 1699111 |
| ItemKNN | middle | 0.0343 | 0.0143 | 99314 | 1379959 |
| ItemKNN | tail | 0.0160 | 0.0038 | 89638 | 1927568 |
| ItemKNN_k50 | head | 0.0633 | 0.0270 | 105208 | 1699111 |
| ItemKNN_k50 | middle | 0.0353 | 0.0147 | 99314 | 1379959 |
| ItemKNN_k50 | tail | 0.0172 | 0.0041 | 89638 | 1927568 |
| MostPopular | head | 0.0238 | 0.0128 | 105208 | 1699111 |
| MostPopular | middle | 0.0000 | 0.0000 | 99314 | 1379959 |
| MostPopular | tail | 0.0000 | 0.0000 | 89638 | 1927568 |
| Random | head | 0.0003 | 0.0002 | 105208 | 1699111 |
| Random | middle | 0.0002 | 0.0002 | 99314 | 1379959 |
| Random | tail | 0.0004 | 0.0002 | 89638 | 1927568 |
| SASRec | head | 0.1215 | 0.0476 | 105208 | 1699111 |
| SASRec | middle | 0.0902 | 0.0362 | 99314 | 1379959 |
| SASRec | tail | 0.0679 | 0.0179 | 89638 | 1927568 |
| SQN | head | 0.1224 | 0.0480 | 105208 | 1699111 |
| SQN | middle | 0.0912 | 0.0366 | 99314 | 1379959 |
| SQN | tail | 0.0684 | 0.0182 | 89638 | 1927568 |

Los CSV contienen también cortes regionales por grupo/quintil, sus intervalos y soporte de unseen.

## Restricción de calidad

Caída relativa de nDCG ≤ 5% frente a SASRec, global y en cada grupo. Una referencia cero o un grupo sin elegibles produce restricción indefinida, no aprobación. Estos controles se usan para elegir solo en validation; en test se informan descriptivamente.

| model | group | nDCG referencia ↑ | nDCG candidato ↑ | Caída relativa (fracción) | eligible_users | passes |
|---|---|---|---|---|---|---|
| ItemKNN | all | 0.2030 | 0.0881 | 0.5662 | 115779 | False |
| ItemKNN | niche | 0.2041 | 0.0949 | 0.5349 | 38593 | False |
| ItemKNN | middle | 0.2106 | 0.0850 | 0.5962 | 38593 | False |
| ItemKNN | mainstream | 0.1943 | 0.0842 | 0.5666 | 38593 | False |
| ItemKNN_k50 | all | 0.2030 | 0.0854 | 0.5792 | 115779 | False |
| ItemKNN_k50 | niche | 0.2041 | 0.0922 | 0.5481 | 38593 | False |
| ItemKNN_k50 | middle | 0.2106 | 0.0828 | 0.6071 | 38593 | False |
| ItemKNN_k50 | mainstream | 0.1943 | 0.0813 | 0.5815 | 38593 | False |
| MostPopular | all | 0.2030 | 0.0207 | 0.8980 | 115779 | False |
| MostPopular | niche | 0.2041 | 0.0126 | 0.9381 | 38593 | False |
| MostPopular | middle | 0.2106 | 0.0237 | 0.8875 | 38593 | False |
| MostPopular | mainstream | 0.1943 | 0.0258 | 0.8674 | 38593 | False |
| Random | all | 0.2030 | 0.0008 | 0.9962 | 115779 | False |
| Random | niche | 0.2041 | 0.0009 | 0.9956 | 38593 | False |
| Random | middle | 0.2106 | 0.0009 | 0.9957 | 38593 | False |
| Random | mainstream | 0.1943 | 0.0005 | 0.9975 | 38593 | False |
| SASRec | all | 0.2030 | 0.2030 | 0.0000 | 115779 | True |
| SASRec | niche | 0.2041 | 0.2041 | 0.0000 | 38593 | True |
| SASRec | middle | 0.2106 | 0.2106 | 0.0000 | 38593 | True |
| SASRec | mainstream | 0.1943 | 0.1943 | 0.0000 | 38593 | True |
| SQN | all | 0.2030 | 0.2047 | -0.0082 | 115779 | True |
| SQN | niche | 0.2041 | 0.2061 | -0.0101 | 38593 | True |
| SQN | middle | 0.2106 | 0.2126 | -0.0094 | 38593 | True |
| SQN | mainstream | 0.1943 | 0.1952 | -0.0048 | 38593 | True |

## Comparaciones pareadas globales (candidato − referencia)

| reference | candidate | metric | estimate | lo | hi | eligible_users | n_boot_valid |
|---|---|---|---|---|---|---|---|
| SASRec | ItemKNN | ndcg | -0.1149 | -0.1164 | -0.1135 | 115779 | 1000 |
| SASRec | ItemKNN | recall | -0.0425 | -0.0434 | -0.0415 | 115779 | 1000 |
| SASRec | ItemKNN | abs_delta_median | -0.8654 | -1.4055 | -0.2825 | 115779 | 1000 |
| SASRec | ItemKNN | delta_median | 31.9051 | 30.9281 | 32.8077 | 115779 | 1000 |
| SASRec | ItemKNN | ndcg_head | -0.0535 | -0.0548 | -0.0522 | 105208 | 1000 |
| SASRec | ItemKNN | recall_micro_head | -0.0184 | -0.0190 | -0.0178 | 105208 | 1000 |
| SASRec | ItemKNN | ndcg_middle | -0.0559 | -0.0572 | -0.0547 | 99314 | 1000 |
| SASRec | ItemKNN | recall_micro_middle | -0.0220 | -0.0225 | -0.0214 | 99314 | 1000 |
| SASRec | ItemKNN | ndcg_tail | -0.0519 | -0.0530 | -0.0508 | 89638 | 1000 |
| SASRec | ItemKNN | recall_micro_tail | -0.0141 | -0.0144 | -0.0138 | 89638 | 1000 |
| SASRec | ItemKNN_k50 | ndcg | -0.1176 | -0.1190 | -0.1161 | 115779 | 1000 |
| SASRec | ItemKNN_k50 | recall | -0.0428 | -0.0438 | -0.0418 | 115779 | 1000 |
| SASRec | ItemKNN_k50 | abs_delta_median | -7.4181 | -7.9018 | -6.9322 | 115779 | 1000 |
| SASRec | ItemKNN_k50 | delta_median | 18.3099 | 17.4173 | 19.1736 | 115779 | 1000 |
| SASRec | ItemKNN_k50 | ndcg_head | -0.0581 | -0.0595 | -0.0567 | 105208 | 1000 |
| SASRec | ItemKNN_k50 | recall_micro_head | -0.0206 | -0.0212 | -0.0200 | 105208 | 1000 |
| SASRec | ItemKNN_k50 | ndcg_middle | -0.0549 | -0.0561 | -0.0538 | 99314 | 1000 |
| SASRec | ItemKNN_k50 | recall_micro_middle | -0.0216 | -0.0221 | -0.0210 | 99314 | 1000 |
| SASRec | ItemKNN_k50 | ndcg_tail | -0.0507 | -0.0518 | -0.0496 | 89638 | 1000 |
| SASRec | ItemKNN_k50 | recall_micro_tail | -0.0138 | -0.0141 | -0.0135 | 89638 | 1000 |
| SASRec | MostPopular | ndcg | -0.1823 | -0.1838 | -0.1807 | 115779 | 1000 |
| SASRec | MostPopular | recall | -0.0923 | -0.0934 | -0.0911 | 115779 | 1000 |
| SASRec | MostPopular | abs_delta_median | 1273.5597 | 1268.4352 | 1278.7645 | 115779 | 1000 |
| SASRec | MostPopular | delta_median | 1315.4559 | 1310.2417 | 1320.7388 | 115779 | 1000 |
| SASRec | MostPopular | ndcg_head | -0.0976 | -0.0990 | -0.0963 | 105208 | 1000 |
| SASRec | MostPopular | recall_micro_head | -0.0348 | -0.0354 | -0.0342 | 105208 | 1000 |
| SASRec | MostPopular | ndcg_middle | -0.0902 | -0.0914 | -0.0890 | 99314 | 1000 |
| SASRec | MostPopular | recall_micro_middle | -0.0362 | -0.0368 | -0.0357 | 99314 | 1000 |
| SASRec | MostPopular | ndcg_tail | -0.0679 | -0.0690 | -0.0668 | 89638 | 1000 |
| SASRec | MostPopular | recall_micro_tail | -0.0179 | -0.0183 | -0.0176 | 89638 | 1000 |
| SASRec | Random | ndcg | -0.2022 | -0.2037 | -0.2007 | 115779 | 1000 |
| SASRec | Random | recall | -0.0989 | -0.0999 | -0.0977 | 115779 | 1000 |
| SASRec | Random | abs_delta_median | 29.9543 | 29.5828 | 30.2974 | 115779 | 1000 |
| SASRec | Random | delta_median | -97.4904 | -98.1731 | -96.8164 | 115779 | 1000 |
| SASRec | Random | ndcg_head | -0.1212 | -0.1224 | -0.1198 | 105208 | 1000 |
| SASRec | Random | recall_micro_head | -0.0474 | -0.0480 | -0.0468 | 105208 | 1000 |
| SASRec | Random | ndcg_middle | -0.0900 | -0.0911 | -0.0887 | 99314 | 1000 |
| SASRec | Random | recall_micro_middle | -0.0361 | -0.0366 | -0.0355 | 99314 | 1000 |
| SASRec | Random | ndcg_tail | -0.0674 | -0.0686 | -0.0663 | 89638 | 1000 |
| SASRec | Random | recall_micro_tail | -0.0177 | -0.0181 | -0.0174 | 89638 | 1000 |
| SASRec | SQN | ndcg | 0.0017 | 0.0012 | 0.0022 | 115779 | 1000 |
| SASRec | SQN | recall | 0.0008 | 0.0003 | 0.0012 | 115779 | 1000 |
| SASRec | SQN | abs_delta_median | 0.9073 | 0.5918 | 1.2218 | 115779 | 1000 |
| SASRec | SQN | delta_median | 2.4837 | 1.9375 | 2.9613 | 115779 | 1000 |
| SASRec | SQN | ndcg_head | 0.0010 | 0.0005 | 0.0014 | 105208 | 1000 |
| SASRec | SQN | recall_micro_head | 0.0005 | 0.0003 | 0.0007 | 105208 | 1000 |
| SASRec | SQN | ndcg_middle | 0.0009 | 0.0005 | 0.0013 | 99314 | 1000 |
| SASRec | SQN | recall_micro_middle | 0.0003 | 0.0001 | 0.0005 | 99314 | 1000 |
| SASRec | SQN | ndcg_tail | 0.0005 | 0.0001 | 0.0009 | 89638 | 1000 |
| SASRec | SQN | recall_micro_tail | 0.0002 | 0.0001 | 0.0004 | 89638 | 1000 |

Las diferencias de medianas son mediana(B) − mediana(A); no mediana de diferencias. Los CSV incluyen comparaciones pareadas de las medidas centrales por grupo y quintil.

## Corridas omitidas por cohorte distinta

| run | users | reason |
|---|---|---|
| SASRec_w50_d64_l2_h2_lr1.0e-03_b512_u1000 | 5000 | different cohort; pilot omitted |
| SASRec_w50_d64_l2_h2_lr1.0e-03_b512_u1000_s43 | 5000 | different cohort; pilot omitted |
| SASRec_w50_d64_l2_h2_lr1.0e-03_b512_u1000_s44 | 5000 | different cohort; pilot omitted |
| SASRec_w50_d64_l2_h2_lr1.0e-03_b512_u1000_s45 | 5000 | different cohort; pilot omitted |
| SASRec_w50_d64_l2_h2_lr1.0e-03_b512_u1000_s46 | 5000 | different cohort; pilot omitted |
| SQN | 5000 | different cohort; pilot omitted |
| SQN_stab_A_d1_r5_g0.5_e1000_u1000 | 5000 | different cohort; pilot omitted |
| SQN_stab_A_d1_r5_g0.5_e1000_u1000_swap_ep10 | 5000 | different cohort; pilot omitted |
| SQN_stab_A_placebo0_d1_r5_g0.5_e1000_u1000 | 5000 | different cohort; pilot omitted |
| SQN_stab_A_placebo0_d1_r5_g0.5_e1000_u1000_swap_ep10 | 5000 | different cohort; pilot omitted |
| SQN_stab_B_d1_r2_g0.5_e1000_u1000 | 5000 | different cohort; pilot omitted |
| SQN_stab_B_d1_r2_g0.5_e1000_u1000_swap | 5000 | different cohort; pilot omitted |
| SQN_stab_B_d1_r2_g0.5_e1000_u1000_swap_ep10 | 5000 | different cohort; pilot omitted |
| SQN_stab_B_d1_r2_g0.5_e1000_u1000_top10 | 5000 | different cohort; pilot omitted |
| SQN_stab_B_placebo0_d1_r2_g0.5_e1000_u1000 | 5000 | different cohort; pilot omitted |
| SQN_stab_B_placebo0_d1_r2_g0.5_e1000_u1000_swap | 5000 | different cohort; pilot omitted |
| SQN_stab_B_placebo0_d1_r2_g0.5_e1000_u1000_swap_ep10 | 5000 | different cohort; pilot omitted |
| SQN_stab_B_placebo0_d1_r2_g0.5_e1000_u1000_top10 | 5000 | different cohort; pilot omitted |
| SQN_stab_B_placebo1_d1_r2_g0.5_e1000_u1000 | 5000 | different cohort; pilot omitted |
| SQN_stab_B_placebo2_d1_r2_g0.5_e1000_u1000 | 5000 | different cohort; pilot omitted |
| SQN_stab_C_d0.2_r1_g0.5_e1000_u1000 | 5000 | different cohort; pilot omitted |
| SQN_stab_C_d0.2_r1_g0.5_e1000_u1000_swap | 5000 | different cohort; pilot omitted |
| SQN_stab_C_d0.2_r1_g0.5_e1000_u1000_swap_ep10 | 5000 | different cohort; pilot omitted |
| SQN_stab_C_d0.2_r1_g0.5_e1000_u1000_top10 | 5000 | different cohort; pilot omitted |
| SQN_stab_C_placebo0_d0.2_r1_g0.5_e1000_u1000 | 5000 | different cohort; pilot omitted |
| SQN_stab_C_placebo0_d0.2_r1_g0.5_e1000_u1000_swap | 5000 | different cohort; pilot omitted |
| SQN_stab_C_placebo0_d0.2_r1_g0.5_e1000_u1000_swap_ep10 | 5000 | different cohort; pilot omitted |
| SQN_stab_C_placebo0_d0.2_r1_g0.5_e1000_u1000_top10 | 5000 | different cohort; pilot omitted |
| SQN_stab_C_placebo1_d0.2_r1_g0.5_e1000_u1000 | 5000 | different cohort; pilot omitted |
| SQN_stab_C_placebo2_d0.2_r1_g0.5_e1000_u1000 | 5000 | different cohort; pilot omitted |
| SQN_stab_D_d0.5_r1_g0.5_e1000_u1000 | 5000 | different cohort; pilot omitted |
| SQN_stab_D_d0.5_r1_g0.5_e1000_u1000_swap_ep10 | 5000 | different cohort; pilot omitted |
| SQN_stab_D_placebo0_d0.5_r1_g0.5_e1000_u1000 | 5000 | different cohort; pilot omitted |
| SQN_stab_D_placebo0_d0.5_r1_g0.5_e1000_u1000_swap_ep10 | 5000 | different cohort; pilot omitted |
| SQN_stab_E_d0_r1_g0.5_e1000_u1000 | 5000 | different cohort; pilot omitted |
| SQN_stab_E_d0_r1_g0.5_e1000_u1000_swap_ep10 | 5000 | different cohort; pilot omitted |
| SQN_stab_E_placebo0_d0_r1_g0.5_e1000_u1000 | 5000 | different cohort; pilot omitted |
| SQN_stab_E_placebo0_d0_r1_g0.5_e1000_u1000_swap_ep10 | 5000 | different cohort; pilot omitted |

## Artefactos reproducibles

Directorio: `data/processed/runs/final_metrics/val`. `manifest.json` identifica listas/configuraciones mediante SHA-256, cohorte, split y parámetros. `estimates.csv`, `intervals.csv`, `paired_comparisons.csv` y `quality_checks.csv` contienen los valores completos. Las listas originales permanecen en su directorio de origen; no se entrenó ningún modelo.
