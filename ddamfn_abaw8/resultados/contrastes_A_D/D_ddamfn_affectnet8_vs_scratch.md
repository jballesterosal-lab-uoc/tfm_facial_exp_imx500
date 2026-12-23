# DDAMFN (AffectNet-8) frente a DDAMFN (desde cero): F1 macro de test (época 10 (fija))

Test: 279749 fotogramas de 66 vídeos de origen. Semillas: 42, 43, 44, 45, 46. Diferencia = DDAMFN (AffectNet-8) − DDAMFN (desde cero), emparejada por semilla.

| Semilla | DDAMFN (desde cero) | DDAMFN (AffectNet-8) | Diferencia |
| ---: | ---: | ---: | ---: |
| 42 | 0,2175 | 0,3228 | 0,1053 |
| 43 | 0,2216 | 0,3265 | 0,1049 |
| 44 | 0,2198 | 0,3318 | 0,1121 |
| 45 | 0,2202 | 0,3195 | 0,0993 |
| 46 | 0,1984 | 0,3079 | 0,1096 |
| **Media ± desv.** | 0,2155 ± 0,0097 | 0,3217 ± 0,0090 | 0,1062 ± 0,0049 |

- DDAMFN (AffectNet-8) mejor en 5 de 5 semillas.
- Prueba t emparejada por semilla (n = 5): t = 48,53, p bilateral = 0,000.
- IC 95 % por bootstrap de vídeos (10000 réplicas), modelos fijos: diferencia [0,0504; 0,1622]; DDAMFN (desde cero) [0,1685; 0,2526]; DDAMFN (AffectNet-8) [0,2646; 0,3645].
- IC 95 % remuestreando vídeos y semillas: diferencia [0,0490; 0,1631]; proporción de réplicas con DDAMFN (AffectNet-8) mejor: 1,000.
