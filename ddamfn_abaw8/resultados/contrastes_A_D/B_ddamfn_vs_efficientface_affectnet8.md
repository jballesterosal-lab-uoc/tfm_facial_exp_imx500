# DDAMFN (AffectNet-8) frente a EfficientFace (AffectNet-8): F1 macro de test (época 10 (fija))

Test: 279749 fotogramas de 66 vídeos de origen. Semillas: 42, 43, 44, 45, 46. Diferencia = DDAMFN (AffectNet-8) − EfficientFace (AffectNet-8), emparejada por semilla.

| Semilla | EfficientFace (AffectNet-8) | DDAMFN (AffectNet-8) | Diferencia |
| ---: | ---: | ---: | ---: |
| 42 | 0,2340 | 0,3228 | 0,0888 |
| 43 | 0,2275 | 0,3265 | 0,0989 |
| 44 | 0,2444 | 0,3318 | 0,0875 |
| 45 | 0,2319 | 0,3195 | 0,0876 |
| 46 | 0,2362 | 0,3079 | 0,0718 |
| **Media ± desv.** | 0,2348 ± 0,0062 | 0,3217 ± 0,0090 | 0,0869 ± 0,0097 |

- DDAMFN (AffectNet-8) mejor en 5 de 5 semillas.
- Prueba t emparejada por semilla (n = 5): t = 19,97, p bilateral = 0,000.
- IC 95 % por bootstrap de vídeos (10000 réplicas), modelos fijos: diferencia [0,0514; 0,1167]; EfficientFace (AffectNet-8) [0,1963; 0,2629]; DDAMFN (AffectNet-8) [0,2646; 0,3645].
- IC 95 % remuestreando vídeos y semillas: diferencia [0,0494; 0,1192]; proporción de réplicas con DDAMFN (AffectNet-8) mejor: 1,000.
