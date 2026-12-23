# EfficientFace (AffectNet-8) frente a EfficientFace (ImageNet): F1 macro de test (época 10 (fija))

Test: 279749 fotogramas de 66 vídeos de origen. Semillas: 42, 43, 44, 45, 46. Diferencia = EfficientFace (AffectNet-8) − EfficientFace (ImageNet), emparejada por semilla.

| Semilla | EfficientFace (ImageNet) | EfficientFace (AffectNet-8) | Diferencia |
| ---: | ---: | ---: | ---: |
| 42 | 0,2317 | 0,2340 | 0,0023 |
| 43 | 0,2026 | 0,2275 | 0,0250 |
| 44 | 0,1990 | 0,2444 | 0,0454 |
| 45 | 0,2087 | 0,2319 | 0,0232 |
| 46 | 0,1808 | 0,2362 | 0,0554 |
| **Media ± desv.** | 0,2046 ± 0,0184 | 0,2348 ± 0,0062 | 0,0302 ± 0,0207 |

- EfficientFace (AffectNet-8) mejor en 5 de 5 semillas.
- Prueba t emparejada por semilla (n = 5): t = 3,26, p bilateral = 0,031.
- IC 95 % por bootstrap de vídeos (10000 réplicas), modelos fijos: diferencia [-0,0066; 0,0679]; EfficientFace (ImageNet) [0,1650; 0,2343]; EfficientFace (AffectNet-8) [0,1963; 0,2629].
- IC 95 % remuestreando vídeos y semillas: diferencia [-0,0106; 0,0719]; proporción de réplicas con EfficientFace (AffectNet-8) mejor: 0,926.
