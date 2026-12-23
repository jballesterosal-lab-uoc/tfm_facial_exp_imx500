# Test FP32 con dos reglas de selección de época

Test: 279749 fotogramas, los mismos para todas las ejecuciones. «Mejor época»: la de mayor F1 macro en la validación propia (regla del entrenamiento). «Época final»: la última (regla fija). Media ± desviación típica muestral.

| Modelo | Semilla | Mejor época | F1 macro (mejor época) | F1 macro (época final) | Exactitud (mejor época) | Exactitud (época final) | Concordancia | Control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| EfficientFace (AffectNet-8) | 42 | 7 | 0,2358 | 0,2340 | 0,3912 | 0,4026 | 0,8359 | – |
| EfficientFace (AffectNet-8) | 43 | 5 | 0,2613 | 0,2275 | 0,4214 | 0,4166 | 0,7468 | – |
| EfficientFace (AffectNet-8) | 44 | 4 | 0,1919 | 0,2444 | 0,3485 | 0,4403 | 0,6647 | – |
| EfficientFace (AffectNet-8) | 45 | 8 | 0,2390 | 0,2319 | 0,4183 | 0,4163 | 0,9120 | – |
| EfficientFace (AffectNet-8) | 46 | 5 | 0,2459 | 0,2362 | 0,4012 | 0,4219 | 0,7058 | – |

## Media ± desviación por modelo

| Modelo | n | F1 macro (mejor época) | F1 macro (época final) | Exactitud (mejor época) | Exactitud (época final) |
| --- | ---: | ---: | ---: | ---: | ---: |
| EfficientFace (AffectNet-8) | 5 | 0,2348 ± 0,0259 | 0,2348 ± 0,0062 | 0,3961 ± 0,0294 | 0,4195 ± 0,0136 |

## F1 por clase en la época final (media ± desviación)

| Clase | EfficientFace (AffectNet-8) |
| --- | ---: |
| Neutral | 0,5554 ± 0,0159 |
| Anger | 0,1061 ± 0,0477 |
| Disgust | 0,0137 ± 0,0081 |
| Fear | 0,0212 ± 0,0202 |
| Happiness | 0,3911 ± 0,0182 |
| Sadness | 0,2006 ± 0,0482 |
| Surprise | 0,1397 ± 0,0180 |
| Other | 0,4506 ± 0,0339 |
