# MobileNetV2 FP32: resumen por semillas

Semillas: 42, 43, 44, 45, 46 (n = 5). Media ± desviación típica muestral. La partición es la misma en todas (semilla de partición 42).

| Semilla | Mejor época | F1 macro val | F1 macro val sin clases de un vídeo | F1 macro test | IC 95 % (bootstrap por vídeo) | Exactitud test |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 42 | 7 | 0,2758 | 0,2800 | 0,2412 | – | 0,4233 |
| 43 | 6 | 0,2246 | 0,2766 | 0,2362 | – | 0,4363 |
| 44 | 9 | 0,2137 | 0,2656 | 0,2489 | – | 0,4469 |
| 45 | 4 | 0,2347 | 0,2734 | 0,2237 | – | 0,4076 |
| 46 | 5 | 0,2271 | 0,2549 | 0,2240 | – | 0,4273 |
| **Media ± desv.** | – | 0,2352 ± 0,0239 | 0,2701 ± 0,0100 | 0,2348 ± 0,0110 | – | 0,4283 ± 0,0147 |

## F1 por clase en test

| Clase | Media ± desv. | Mín. | Máx. |
| --- | ---: | ---: | ---: |
| Neutral | 0,5603 ± 0,0212 | 0,5238 | 0,5757 |
| Anger | 0,1375 ± 0,0957 | 0,0164 | 0,2279 |
| Disgust | 0,0051 ± 0,0064 | 0,0000 | 0,0154 |
| Fear | 0,0224 ± 0,0136 | 0,0117 | 0,0439 |
| Happiness | 0,3809 ± 0,0205 | 0,3522 | 0,4082 |
| Sadness | 0,1624 ± 0,0413 | 0,1003 | 0,2149 |
| Surprise | 0,1473 ± 0,0263 | 0,1256 | 0,1807 |
| Other | 0,4627 ± 0,0201 | 0,4458 | 0,4954 |
