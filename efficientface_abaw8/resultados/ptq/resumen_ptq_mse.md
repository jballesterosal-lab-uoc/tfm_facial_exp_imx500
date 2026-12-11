# PTQ (ptq_mse) frente a FP32 en el test, época 10

Test: 279749 fotogramas de 66 vídeos de origen. F1 PTQ = media de las semillas de calibración; ΔF1 = F1 PTQ − F1 FP32 sobre los mismos fotogramas. Memoria: informe del conversor (calibración 42).

| Modelo | Semilla | F1 FP32 | F1 PTQ por calibración | F1 PTQ | ΔF1 | Concordancia | Memoria | Avisos del conversor |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| efficientface | 42 | 0,2317 | 42: 0,2198; 43: 0,2196; 44: 0,2195 | 0,2196 | -0,0121 | 0,8889 | 1.87MB (24%) | 22 |
| efficientface | 43 | 0,2026 | 42: 0,2041; 43: 0,2043; 44: 0,2040 | 0,2041 | 0,0015 | 0,8928 | 1.87MB (24%) | 22 |
| efficientface | 44 | 0,1990 | 42: 0,2015; 43: 0,2004; 44: 0,2012 | 0,2011 | 0,0021 | 0,9082 | 1.87MB (24%) | 22 |
| efficientface | 45 | 0,2087 | 42: 0,2075; 43: 0,2063; 44: 0,2071 | 0,2070 | -0,0017 | 0,8816 | 1.87MB (24%) | 22 |
| efficientface | 46 | 0,1808 | 42: 0,1816; 43: 0,1801; 44: 0,1814 | 0,1810 | 0,0002 | 0,9152 | 1.87MB (24%) | 22 |
| mobilenetv2 | 42 | 0,2157 | 42: 0,2137; 43: 0,2135; 44: 0,2142 | 0,2138 | -0,0019 | 0,9324 | 3.11MB (39%) | 0 |
| mobilenetv2 | 43 | 0,2363 | 42: 0,2360; 43: 0,2356; 44: 0,2357 | 0,2357 | -0,0006 | 0,9194 | 3.11MB (39%) | 0 |
| mobilenetv2 | 44 | 0,2513 | 42: 0,2594; 43: 0,2592; 44: 0,2589 | 0,2592 | 0,0079 | 0,9175 | 3.11MB (39%) | 0 |
| mobilenetv2 | 45 | 0,2361 | 42: 0,2370; 43: 0,2372; 44: 0,2377 | 0,2373 | 0,0012 | 0,9210 | 3.11MB (39%) | 0 |
| mobilenetv2 | 46 | 0,2260 | 42: 0,2278; 43: 0,2278; 44: 0,2278 | 0,2278 | 0,0018 | 0,9265 | 3.11MB (39%) | 0 |

## Por modelo (media ± desviación entre semillas de entrenamiento)

| Modelo | n | F1 FP32 | F1 PTQ | ΔF1 | IC 95 % ΔF1 (vídeos) | DT entre calibraciones | Concordancia | Exactitud FP32 → PTQ |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| efficientface | 5 | 0,2046 ± 0,0184 | 0,2026 ± 0,0140 | -0,0020 ± 0,0058 | [-0,0046; 0,0014] | 0,0005 | 0,8973 ± 0,0139 | 0,3504 ± 0,0085 → 0,3473 ± 0,0134 |
| mobilenetv2 | 5 | 0,2331 ± 0,0133 | 0,2348 ± 0,0165 | 0,0017 ± 0,0038 | [-0,0022; 0,0058] | 0,0002 | 0,9234 ± 0,0061 | 0,4405 ± 0,0175 → 0,4394 ± 0,0189 |

## mobilenetv2 − efficientface (emparejado por semilla)

| | Diferencia de F1 macro | IC 95 % (vídeos) |
| --- | ---: | --- |
| FP32 | 0,0285 ± 0,0267 | [-0,0107; 0,0684] |
| PTQ | 0,0322 ± 0,0242 | [-0,0048; 0,0696] |

mobilenetv2 mejor tras la PTQ en 4 de 5 semillas; prueba t emparejada: t = 2,98, p = 0,041.
