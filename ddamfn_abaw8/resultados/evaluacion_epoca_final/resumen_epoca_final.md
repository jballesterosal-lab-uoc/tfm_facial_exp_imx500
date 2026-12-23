# Test FP32 con dos reglas de selección de época

Test: 279749 fotogramas, los mismos para todas las ejecuciones. «Mejor época»: la de mayor F1 macro en la validación propia (regla del entrenamiento). «Época final»: la última (regla fija). Media ± desviación típica muestral.

| Modelo | Semilla | Mejor época | F1 macro (mejor época) | F1 macro (época final) | Exactitud (mejor época) | Exactitud (época final) | Concordancia | Control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| DDAMFN (AffectNet-8) | 42 | 7 | 0,3346 | 0,3228 | 0,5171 | 0,5175 | 0,9003 | – |
| DDAMFN (AffectNet-8) | 43 | 7 | 0,3210 | 0,3265 | 0,5104 | 0,5135 | 0,8957 | – |
| DDAMFN (AffectNet-8) | 44 | 6 | 0,3137 | 0,3318 | 0,4973 | 0,5177 | 0,8316 | – |
| DDAMFN (AffectNet-8) | 45 | 2 | 0,2995 | 0,3195 | 0,4892 | 0,5058 | 0,7081 | – |
| DDAMFN (AffectNet-8) | 46 | 3 | 0,2797 | 0,3079 | 0,4301 | 0,5069 | 0,6843 | – |
| DDAMFN (desde cero) | 42 | 5 | 0,2052 | 0,2175 | 0,3640 | 0,3810 | 0,7139 | – |
| DDAMFN (desde cero) | 43 | 6 | 0,1918 | 0,2216 | 0,3439 | 0,3809 | 0,7307 | – |
| DDAMFN (desde cero) | 44 | 5 | 0,1794 | 0,2198 | 0,3515 | 0,3646 | 0,6771 | – |
| DDAMFN (desde cero) | 45 | 10 | 0,2202 | 0,2202 | 0,3734 | 0,3734 | 1,0000 | idéntico |
| DDAMFN (desde cero) | 46 | 8 | 0,1882 | 0,1984 | 0,3239 | 0,3403 | 0,8420 | – |

## Media ± desviación por modelo

| Modelo | n | F1 macro (mejor época) | F1 macro (época final) | Exactitud (mejor época) | Exactitud (época final) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DDAMFN (AffectNet-8) | 5 | 0,3097 ± 0,0210 | 0,3217 ± 0,0090 | 0,4888 ± 0,0346 | 0,5123 ± 0,0057 |
| DDAMFN (desde cero) | 5 | 0,1969 ± 0,0160 | 0,2155 ± 0,0097 | 0,3514 ± 0,0191 | 0,3681 ± 0,0169 |

## F1 por clase en la época final (media ± desviación)

| Clase | DDAMFN (AffectNet-8) | DDAMFN (desde cero) |
| --- | ---: | ---: |
| Neutral | 0,5898 ± 0,0068 | 0,5023 ± 0,0235 |
| Anger | 0,2369 ± 0,0595 | 0,0774 ± 0,0287 |
| Disgust | 0,0256 ± 0,0122 | 0,0023 ± 0,0037 |
| Fear | 0,0491 ± 0,0396 | 0,0223 ± 0,0257 |
| Happiness | 0,4983 ± 0,0211 | 0,3568 ± 0,0292 |
| Sadness | 0,4297 ± 0,0087 | 0,2297 ± 0,0194 |
| Surprise | 0,1784 ± 0,0379 | 0,1750 ± 0,0226 |
| Other | 0,5659 ± 0,0178 | 0,3580 ± 0,0281 |
