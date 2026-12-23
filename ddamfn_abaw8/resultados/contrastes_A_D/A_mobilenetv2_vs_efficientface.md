# MobileNetV2 frente a EfficientFace: F1 macro de test (época 10 (fija))

Test: 279749 fotogramas de 66 vídeos de origen. Semillas: 42, 43, 44, 45, 46. Diferencia = MobileNetV2 − EfficientFace, emparejada por semilla.

| Semilla | EfficientFace | MobileNetV2 | Diferencia |
| ---: | ---: | ---: | ---: |
| 42 | 0,2317 | 0,2157 | -0,0161 |
| 43 | 0,2026 | 0,2363 | 0,0337 |
| 44 | 0,1990 | 0,2513 | 0,0523 |
| 45 | 0,2087 | 0,2361 | 0,0274 |
| 46 | 0,1808 | 0,2260 | 0,0451 |
| **Media ± desv.** | 0,2046 ± 0,0184 | 0,2331 ± 0,0133 | 0,0285 ± 0,0267 |

- MobileNetV2 mejor en 4 de 5 semillas.
- Prueba t emparejada por semilla (n = 5): t = 2,38, p bilateral = 0,076.
- IC 95 % por bootstrap de vídeos (10000 réplicas), modelos fijos: diferencia [-0,0107; 0,0684]; EfficientFace [0,1650; 0,2343]; MobileNetV2 [0,1924; 0,2642].
- IC 95 % remuestreando vídeos y semillas: diferencia [-0,0155; 0,0739]; proporción de réplicas con MobileNetV2 mejor: 0,895.
