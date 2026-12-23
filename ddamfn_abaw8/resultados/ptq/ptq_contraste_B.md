# PTQ (ptq_mse) frente a FP32 en el test, época 10

Test: 279749 fotogramas de 66 vídeos de origen. F1 PTQ = media de las semillas de calibración; ΔF1 = F1 PTQ − F1 FP32 sobre los mismos fotogramas. Memoria: informe del conversor (calibración 42).

| Modelo | Semilla | F1 FP32 | F1 PTQ por calibración | F1 PTQ | ΔF1 | Concordancia | Memoria | Avisos del conversor |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| ddamfn_affectnet8 | 42 | 0,3228 | 42: 0,3146; 43: 0,3142; 44: 0,3148 | 0,3146 | -0,0082 | 0,9065 | 7.15MB (90%) | 23 |
| ddamfn_affectnet8 | 43 | 0,3265 | 42: 0,3261; 43: 0,3266; 44: 0,3262 | 0,3263 | -0,0002 | 0,8974 | 7.15MB (90%) | 22 |
| ddamfn_affectnet8 | 44 | 0,3318 | 42: 0,3193; 43: 0,3188; 44: 0,3200 | 0,3194 | -0,0125 | 0,8997 | 7.15MB (90%) | 22 |
| ddamfn_affectnet8 | 45 | 0,3195 | 42: 0,3145; 43: 0,3154; 44: 0,3153 | 0,3150 | -0,0045 | 0,8995 | 7.15MB (90%) | 22 |
| ddamfn_affectnet8 | 46 | 0,3079 | 42: 0,3066; 43: 0,3059; 44: 0,3058 | 0,3061 | -0,0018 | 0,8998 | 7.15MB (90%) | 22 |
| efficientface_affectnet8 | 42 | 0,2340 | 42: 0,2357; 43: 0,2351; 44: 0,2355 | 0,2355 | 0,0014 | 0,9483 | 1.87MB (24%) | 20 |
| efficientface_affectnet8 | 43 | 0,2275 | 42: 0,2277; 43: 0,2280; 44: 0,2278 | 0,2279 | 0,0003 | 0,9479 | 1.87MB (24%) | 20 |
| efficientface_affectnet8 | 44 | 0,2444 | 42: 0,2449; 43: 0,2448; 44: 0,2446 | 0,2448 | 0,0004 | 0,9476 | 1.87MB (24%) | 20 |
| efficientface_affectnet8 | 45 | 0,2319 | 42: 0,2287; 43: 0,2292; 44: 0,2290 | 0,2290 | -0,0029 | 0,9486 | 1.87MB (24%) | 20 |
| efficientface_affectnet8 | 46 | 0,2362 | 42: 0,2377; 43: 0,2371; 44: 0,2375 | 0,2374 | 0,0013 | 0,9389 | 1.87MB (24%) | 20 |

## Por modelo (media ± desviación entre semillas de entrenamiento)

| Modelo | n | F1 FP32 | F1 PTQ | ΔF1 | IC 95 % ΔF1 (vídeos) | DT entre calibraciones | Concordancia | Exactitud FP32 → PTQ |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| ddamfn_affectnet8 | 5 | 0,3217 ± 0,0090 | 0,3163 ± 0,0074 | -0,0054 ± 0,0050 | [-0,0127; -0,0005] | 0,0004 | 0,9006 ± 0,0035 | 0,5123 ± 0,0057 → 0,5127 ± 0,0037 |
| efficientface_affectnet8 | 5 | 0,2348 ± 0,0062 | 0,2349 ± 0,0069 | 0,0001 ± 0,0018 | [-0,0015; 0,0026] | 0,0002 | 0,9463 ± 0,0042 | 0,4195 ± 0,0136 → 0,4214 ± 0,0138 |

## efficientface_affectnet8 − ddamfn_affectnet8 (emparejado por semilla)

| | Diferencia de F1 macro | IC 95 % (vídeos) |
| --- | ---: | --- |
| FP32 | -0,0869 ± 0,0097 | [-0,1167; -0,0514] |
| PTQ | -0,0814 ± 0,0115 | [-0,1110; -0,0435] |

efficientface_affectnet8 mejor tras la PTQ en 0 de 5 semillas; prueba t emparejada: t = -15,87, p = 0,000.
