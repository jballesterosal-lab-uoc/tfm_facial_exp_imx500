# PTQ (ptq_mse) frente a FP32 en el test, época 10

Test: 279749 fotogramas de 66 vídeos de origen. F1 PTQ = media de las semillas de calibración; ΔF1 = F1 PTQ − F1 FP32 sobre los mismos fotogramas. Memoria: informe del conversor (calibración 42).

| Modelo | Semilla | F1 FP32 | F1 PTQ por calibración | F1 PTQ | ΔF1 | Concordancia | Memoria | Avisos del conversor |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| efficientface | 42 | 0,2317 | 42: 0,2198; 43: 0,2196; 44: 0,2195 | 0,2196 | -0,0121 | 0,8889 | 1.87MB (24%) | 22 |
| efficientface | 43 | 0,2026 | 42: 0,2041; 43: 0,2043; 44: 0,2040 | 0,2041 | 0,0015 | 0,8928 | 1.87MB (24%) | 22 |
| efficientface | 44 | 0,1990 | 42: 0,2015; 43: 0,2004; 44: 0,2012 | 0,2011 | 0,0021 | 0,9082 | 1.87MB (24%) | 22 |
| efficientface | 45 | 0,2087 | 42: 0,2075; 43: 0,2063; 44: 0,2071 | 0,2070 | -0,0017 | 0,8816 | 1.87MB (24%) | 22 |
| efficientface | 46 | 0,1808 | 42: 0,1816; 43: 0,1801; 44: 0,1814 | 0,1810 | 0,0002 | 0,9152 | 1.87MB (24%) | 22 |
| efficientface_affectnet8 | 42 | 0,2340 | 42: 0,2357; 43: 0,2351; 44: 0,2355 | 0,2355 | 0,0014 | 0,9483 | 1.87MB (24%) | 20 |
| efficientface_affectnet8 | 43 | 0,2275 | 42: 0,2277; 43: 0,2280; 44: 0,2278 | 0,2279 | 0,0003 | 0,9479 | 1.87MB (24%) | 20 |
| efficientface_affectnet8 | 44 | 0,2444 | 42: 0,2449; 43: 0,2448; 44: 0,2446 | 0,2448 | 0,0004 | 0,9476 | 1.87MB (24%) | 20 |
| efficientface_affectnet8 | 45 | 0,2319 | 42: 0,2287; 43: 0,2292; 44: 0,2290 | 0,2290 | -0,0029 | 0,9486 | 1.87MB (24%) | 20 |
| efficientface_affectnet8 | 46 | 0,2362 | 42: 0,2377; 43: 0,2371; 44: 0,2375 | 0,2374 | 0,0013 | 0,9389 | 1.87MB (24%) | 20 |

## Por modelo (media ± desviación entre semillas de entrenamiento)

| Modelo | n | F1 FP32 | F1 PTQ | ΔF1 | IC 95 % ΔF1 (vídeos) | DT entre calibraciones | Concordancia | Exactitud FP32 → PTQ |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| efficientface | 5 | 0,2046 ± 0,0184 | 0,2026 ± 0,0140 | -0,0020 ± 0,0058 | [-0,0046; 0,0014] | 0,0005 | 0,8973 ± 0,0139 | 0,3504 ± 0,0085 → 0,3473 ± 0,0134 |
| efficientface_affectnet8 | 5 | 0,2348 ± 0,0062 | 0,2349 ± 0,0069 | 0,0001 ± 0,0018 | [-0,0015; 0,0026] | 0,0002 | 0,9463 ± 0,0042 | 0,4195 ± 0,0136 → 0,4214 ± 0,0138 |

## efficientface_affectnet8 − efficientface (emparejado por semilla)

| | Diferencia de F1 macro | IC 95 % (vídeos) |
| --- | ---: | --- |
| FP32 | 0,0302 ± 0,0207 | [-0,0066; 0,0679] |
| PTQ | 0,0323 ± 0,0170 | [-0,0034; 0,0684] |

efficientface_affectnet8 mejor tras la PTQ en 5 de 5 semillas; prueba t emparejada: t = 4,24, p = 0,013.
