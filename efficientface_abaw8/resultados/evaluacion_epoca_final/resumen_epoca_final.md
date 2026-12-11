# Test FP32 con dos reglas de selección de época

Test: 279749 fotogramas, los mismos para todas las ejecuciones. «Mejor época»: la de mayor F1 macro en la validación propia (regla del entrenamiento). «Época final»: la última (regla fija). Media ± desviación típica muestral.

| Modelo | Semilla | Mejor época | F1 macro (mejor época) | F1 macro (época final) | Exactitud (mejor época) | Exactitud (época final) | Concordancia | Control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| EfficientFace | 42 | 1 | 0,1188 | 0,2317 | 0,2278 | 0,3519 | 0,3334 | – |
| EfficientFace | 43 | 10 | 0,2026 | 0,2026 | 0,3547 | 0,3547 | 1,0000 | idéntico |
| EfficientFace | 44 | 10 | 0,1990 | 0,1990 | 0,3564 | 0,3564 | 1,0000 | idéntico |
| EfficientFace | 45 | 9 | 0,2067 | 0,2087 | 0,3539 | 0,3537 | 0,9585 | – |
| EfficientFace | 46 | 6 | 0,1871 | 0,1808 | 0,3497 | 0,3354 | 0,8521 | – |
| MobileNetV2 | 42 | 7 | 0,2412 | 0,2157 | 0,4233 | 0,4104 | 0,8684 | – |
| MobileNetV2 | 43 | 6 | 0,2362 | 0,2363 | 0,4363 | 0,4463 | 0,8433 | – |
| MobileNetV2 | 44 | 9 | 0,2489 | 0,2513 | 0,4469 | 0,4469 | 0,9627 | – |
| MobileNetV2 | 45 | 4 | 0,2237 | 0,2361 | 0,4076 | 0,4433 | 0,7380 | – |
| MobileNetV2 | 46 | 5 | 0,2240 | 0,2260 | 0,4273 | 0,4557 | 0,8014 | – |

## Media ± desviación por modelo

| Modelo | n | F1 macro (mejor época) | F1 macro (época final) | Exactitud (mejor época) | Exactitud (época final) |
| --- | ---: | ---: | ---: | ---: | ---: |
| EfficientFace | 5 | 0,1828 ± 0,0365 | 0,2046 ± 0,0184 | 0,3285 ± 0,0564 | 0,3504 ± 0,0085 |
| MobileNetV2 | 5 | 0,2348 ± 0,0110 | 0,2331 ± 0,0133 | 0,4283 ± 0,0147 | 0,4405 ± 0,0175 |

## F1 por clase en la época final (media ± desviación)

| Clase | EfficientFace | MobileNetV2 |
| --- | ---: | ---: |
| Neutral | 0,4163 ± 0,0275 | 0,5641 ± 0,0167 |
| Anger | 0,0963 ± 0,1224 | 0,1107 ± 0,0776 |
| Disgust | 0,0062 ± 0,0077 | 0,0016 ± 0,0022 |
| Fear | 0,0528 ± 0,0441 | 0,0186 ± 0,0105 |
| Happiness | 0,3457 ± 0,0345 | 0,3964 ± 0,0137 |
| Sadness | 0,1805 ± 0,0438 | 0,1345 ± 0,0378 |
| Surprise | 0,1241 ± 0,0402 | 0,1616 ± 0,0298 |
| Other | 0,4146 ± 0,0272 | 0,4770 ± 0,0309 |
