# Contrastes principales A–D (F1 macro de test en FP32, época 10 fija)

Protocolo fijado el 14/12/2026 (`ddamfn_abaw8/PROTOCOLO_comparacion_ampliada.md`). Diferencia = B − A, emparejada por semilla (42–46). IC 95 % por bootstrap de vídeos de origen (10.000 réplicas, semilla 42). Holm sobre los p bilaterales de la prueba t emparejada (n = 5) de los cuatro contrastes.

| Contraste | A | B | F1 A | F1 B | Diferencia B − A | Semillas con B mejor | t | p | p Holm | IC 95 % (vídeos) | IC 95 % (vídeos y semillas) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | EfficientFace | MobileNetV2 | 0,2046 ± 0,0184 | 0,2331 ± 0,0133 | +0,0285 ± 0,0267 | 4 de 5 | 2.38 | 0.076 | 0.076 | [-0,0107; +0,0684] | [-0,0155; +0,0739] |
| B | EfficientFace (AffectNet-8) | DDAMFN (AffectNet-8) | 0,2348 ± 0,0062 | 0,3217 ± 0,0090 | +0,0869 ± 0,0097 | 5 de 5 | 19.97 | 3.7e-05 | 0.00011 | [+0,0514; +0,1167] | [+0,0494; +0,1192] |
| C | EfficientFace (ImageNet) | EfficientFace (AffectNet-8) | 0,2046 ± 0,0184 | 0,2348 ± 0,0062 | +0,0302 ± 0,0207 | 5 de 5 | 3.26 | 0.031 | 0.062 | [-0,0066; +0,0679] | [-0,0106; +0,0719] |
| D | DDAMFN (desde cero) | DDAMFN (AffectNet-8) | 0,2155 ± 0,0097 | 0,3217 ± 0,0090 | +0,1062 ± 0,0049 | 5 de 5 | 48.53 | 1.1e-06 | 4.3e-06 | [+0,0504; +0,1622] | [+0,0490; +0,1631] |
