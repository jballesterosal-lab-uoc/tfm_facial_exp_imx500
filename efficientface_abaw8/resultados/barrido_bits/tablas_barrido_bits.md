# Barrido de bits (semilla 42, calibración 42, prueba completa)

ΔF1 macro frente a FP32 [IC 95 % por bootstrap de vídeos de origen, 10.000 réplicas, sin corregir por el número de comparaciones]. En negrita, los IC que excluyen el 0. Los bits son el objetivo pedido; los reales están en la segunda tabla y en barrido_bits.csv. Estudio descriptivo, con una sola semilla de entrenamiento.

| Curva | Bits | MobileNetV2 (FP32: 0,2157) | EfficientFace (FP32: 0,2317) | DDAMFN (AffectNet-8) (FP32: 0,3228) |
|---|---|---|---|---|
| Precisión única | 8 | −0,0020 [−0,0058; +0,0010] | **−0,0119 [−0,0177; −0,0008]** | −0,0082 [−0,0184; +0,0004] |
| Precisión única | 7 | +0,0001 [−0,0053; +0,0043] | −0,0005 [−0,0074; +0,0068] | −0,0078 [−0,0186; +0,0015] |
| Precisión única | 6 | +0,0086 [−0,0056; +0,0186] | **−0,0329 [−0,0484; −0,0025]** | −0,0088 [−0,0199; +0,0006] |
| Precisión única | 5 | −0,0019 [−0,0134; +0,0117] | **−0,0776 [−0,1028; −0,0350]** | **−0,0140 [−0,0303; −0,0013]** |
| Precisión única | 4 | −0,0108 [−0,0256; +0,0067] | **−0,1566 [−0,1950; −0,0869]** | **−0,0648 [−0,0971; −0,0290]** |
| Precisión única | 3 | **−0,0992 [−0,1363; −0,0498]** | **−0,1891 [−0,2301; −0,1129]** | **−0,1462 [−0,1894; −0,0899]** |
| Precisión única | 2 | **−0,1589 [−0,1833; −0,1258]** | **−0,2039 [−0,2435; −0,1285]** | **−0,2658 [−0,3101; −0,2089]** |
| Precisión mixta | 7 | −0,0024 [−0,0072; +0,0030] | **−0,0120 [−0,0176; −0,0012]** | **−0,0146 [−0,0255; −0,0049]** |
| Precisión mixta | 6 | −0,0080 [−0,0140; +0,0001] | −0,0073 [−0,0135; +0,0034] | **−0,0147 [−0,0288; −0,0042]** |
| Precisión mixta | 5 | **−0,0126 [−0,0203; −0,0026]** | −0,0209 [−0,0371; +0,0001] | **−0,0271 [−0,0463; −0,0088]** |
| Precisión mixta | 4 | −0,0078 [−0,0167; +0,0013] | **−0,0371 [−0,0627; −0,0037]** | **−0,0508 [−0,0754; −0,0182]** |
| Precisión mixta | 3 | **−0,0556 [−0,0807; −0,0235]** | **−0,0949 [−0,1292; −0,0379]** | **−0,2094 [−0,2567; −0,1508]** |
| Precisión mixta con GPTQ | 8 | **−0,0061 [−0,0117; −0,0010]** | −0,0005 [−0,0064; +0,0075] | −0,0078 [−0,0155; +0,0030] |
| Precisión mixta con GPTQ | 6 | **−0,0156 [−0,0241; −0,0021]** | −0,0039 [−0,0096; +0,0049] | −0,0169 [−0,0290; +0,0022] |
| Precisión mixta con GPTQ | 4 | −0,0026 [−0,0165; +0,0138] | −0,0024 [−0,0119; +0,0065] | +0,0055 [−0,0100; +0,0219] |
| Precisión mixta con GPTQ | 3 | −0,0280 [−0,0572; +0,0056] | −0,0296 [−0,0472; +0,0002] | +0,0019 [−0,0239; +0,0293] |

## Configuraciones desplegables en el IMX500

Memoria total según el conversor 3.18.2 (sus MB son MiB) y porcentaje de uso que indica su informe.

| Modelo | Variante | Bits medios reales | F1 macro (prueba) | F1 macro (validación) | Memoria (MiB) | % |
|---|---|---|---|---|---|---|
| MobileNetV2 | ptq_mse | 8,00 | 0,2137 | 0,2313 | 3,11 | 39 |
| MobileNetV2 | ptq_w4 | 4,00 | 0,2049 | 0,2377 | 2,03 | 26 |
| MobileNetV2 | ptq_w2 | 2,00 | 0,0568 | 0,0535 | 1,49 | 19 |
| MobileNetV2 | mp_w875 | 6,98 | 0,2133 | 0,2345 | 2,84 | 36 |
| MobileNetV2 | mp_w75 | 5,86 | 0,2076 | 0,2304 | 2,55 | 32 |
| MobileNetV2 | mp_w625 | 4,93 | 0,2031 | 0,2253 | 2,31 | 29 |
| MobileNetV2 | mp_w50 | 3,99 | 0,2079 | 0,2329 | 2,04 | 26 |
| MobileNetV2 | mp_w375 | 3,00 | 0,1600 | 0,2462 | 1,76 | 22 |
| MobileNetV2 | gptq | 8,00 | 0,2096 | 0,2296 | 3,11 | 39 |
| MobileNetV2 | mp_w75_gptq | 5,86 | 0,2000 | 0,2299 | 2,55 | 32 |
| MobileNetV2 | mp_w50_gptq | 3,99 | 0,2130 | 0,2346 | 2,04 | 26 |
| MobileNetV2 | mp_w375_gptq | 3,00 | 0,1876 | 0,2102 | 1,76 | 22 |
| EfficientFace | ptq_mse | 8,00 | 0,2198 | 0,1749 | 1,87 | 24 |
| EfficientFace | ptq_w4 | 4,00 | 0,0751 | 0,0663 | 1,16 | 15 |
| EfficientFace | ptq_w2 | 2,00 | 0,0278 | 0,0344 | 0,81 | 11 |
| EfficientFace | mp_w875 | 6,49 | 0,2198 | 0,1745 | 1,64 | 21 |
| EfficientFace | mp_w75 | 5,98 | 0,2244 | 0,1760 | 1,54 | 20 |
| EfficientFace | mp_w625 | 5,00 | 0,2109 | 0,1705 | 1,35 | 17 |
| EfficientFace | mp_w50 | 4,00 | 0,1946 | 0,1691 | 1,19 | 15 |
| EfficientFace | mp_w375 | 3,00 | 0,1368 | 0,1495 | 1,00 | 13 |
| EfficientFace | gptq | 8,00 | 0,2313 | 0,1819 | 1,87 | 24 |
| EfficientFace | mp_w75_gptq | 5,98 | 0,2278 | 0,1787 | 1,54 | 20 |
| EfficientFace | mp_w50_gptq | 4,00 | 0,2294 | 0,1775 | 1,19 | 15 |
| EfficientFace | mp_w375_gptq | 3,00 | 0,2021 | 0,1599 | 1,00 | 13 |
| DDAMFN (AffectNet-8) | ptq_mse | 8,00 | 0,3146 | 0,3951 | 7,15 | 90 |
| DDAMFN (AffectNet-8) | ptq_w4 | 4,00 | 0,2580 | 0,3679 | 4,80 | 60 |
| DDAMFN (AffectNet-8) | ptq_w2 | 2,00 | 0,0570 | 0,0535 | 3,65 | 46 |
| DDAMFN (AffectNet-8) | mp_w875 | 7,00 | 0,3082 | 0,3950 | 6,57 | 83 |
| DDAMFN (AffectNet-8) | mp_w75 | 6,00 | 0,3081 | 0,3835 | 5,97 | 75 |
| DDAMFN (AffectNet-8) | mp_w625 | 5,00 | 0,2957 | 0,3755 | 5,48 | 69 |
| DDAMFN (AffectNet-8) | mp_w50 | 4,00 | 0,2720 | 0,3431 | 4,93 | 62 |
| DDAMFN (AffectNet-8) | mp_w375 | 3,00 | 0,1134 | 0,1113 | 4,37 | 55 |
| DDAMFN (AffectNet-8) | gptq | 8,00 | 0,3150 | 0,3948 | 7,15 | 90 |
| DDAMFN (AffectNet-8) | mp_w75_gptq | 6,00 | 0,3059 | 0,3885 | 5,97 | 75 |
| DDAMFN (AffectNet-8) | mp_w50_gptq | 4,00 | 0,3284 | 0,3979 | 4,93 | 62 |
| DDAMFN (AffectNet-8) | mp_w375_gptq | 3,00 | 0,3248 | 0,3821 | 4,37 | 55 |
