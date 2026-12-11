# Comparación FP32 frente a variantes cuantizadas

### Validación propia (n = 18.262 fotogramas, 31 vídeos de origen)

FP32: F1 macro 0.1824 · exactitud 0.3565

| Variante | Semillas | F1 macro (media ± DT) | ΔF1 (media ± DT) | IC 95 % ΔF1 (semilla principal) | Concordancia con FP32 | Pesos teóricos (MB) | Bits de pesos (principal) |
|---|---|---|---|---|---|---|---|
| ptq_mse | 3 | 0.1745 ± 0.0003 | -0.0079 ± 0.0003 | [-0.0124, -0.0004] | 92.08 % | 1.258 | 8 b: 1.26 M |
| ptq_minmax | 1 | 0.1797 ± — | -0.0027 ± — | [-0.0082, +0.0046] | 90.57 % | 1.258 | 8 b: 1.26 M |
| ptq_kl | 1 | 0.0021 ± — | -0.1803 ± — | [-0.2080, -0.1408] | 0.02 % | 1.258 | 8 b: 1.26 M |
| gptq | 1 | 0.1819 ± — | -0.0005 ± — | [-0.0065, +0.0105] | 91.38 % | 1.258 | 8 b: 1.26 M |
| mp_w75 | 1 | 0.1760 ± — | -0.0065 ± — | [-0.0112, +0.0021] | 89.32 % | 0.940 | 4 b: 0.64 M, 8 b: 0.62 M |
| mp_w50 | 1 | 0.1691 ± — | -0.0134 ± — | [-0.0284, +0.0027] | 80.37 % | 0.629 | 2 b: 0.53 M, 4 b: 0.46 M, 8 b: 0.26 M |
| mp_w50_gptq | 1 | 0.1775 ± — | -0.0049 ± — | [-0.0140, +0.0140] | 84.42 % | 0.629 | 2 b: 0.53 M, 4 b: 0.46 M, 8 b: 0.26 M |

### Test del TFM (n = 279.749 fotogramas, 66 vídeos de origen)

FP32: F1 macro 0.2317 · exactitud 0.3519

| Variante | Semillas | F1 macro (media ± DT) | ΔF1 (media ± DT) | IC 95 % ΔF1 (semilla principal) | Concordancia con FP32 | Pesos teóricos (MB) | Bits de pesos (principal) |
|---|---|---|---|---|---|---|---|
| ptq_mse | 3 | 0.2196 ± 0.0002 | -0.0121 ± 0.0002 | [-0.0175, -0.0005] | 88.89 % | 1.258 | 8 b: 1.26 M |
| ptq_minmax | 1 | 0.2270 ± — | -0.0047 ± — | [-0.0089, +0.0031] | 88.69 % | 1.258 | 8 b: 1.26 M |
| ptq_kl | 1 | 0.0043 ± — | -0.2274 ± — | [-0.2669, -0.1524] | 0.14 % | 1.258 | 8 b: 1.26 M |
| gptq | 1 | 0.2313 ± — | -0.0005 ± — | [-0.0063, +0.0074] | 90.34 % | 1.258 | 8 b: 1.26 M |
| mp_w75 | 1 | 0.2244 ± — | -0.0073 ± — | [-0.0131, +0.0032] | 88.29 % | 0.940 | 4 b: 0.64 M, 8 b: 0.62 M |
| mp_w50 | 1 | 0.1946 ± — | -0.0371 ± — | [-0.0621, -0.0034] | 72.16 % | 0.629 | 2 b: 0.53 M, 4 b: 0.46 M, 8 b: 0.26 M |
| mp_w50_gptq | 1 | 0.2294 ± — | -0.0024 ± — | [-0.0119, +0.0068] | 85.48 % | 0.629 | 2 b: 0.53 M, 4 b: 0.46 M, 8 b: 0.26 M |

## Selección para el sensor (con validación, no con test)

Variante con mayor F1 macro medio en VALIDACIÓN: **gptq** (0.1819 ± —). Ventaja sobre ptq_mse: +0.0074; DT entre semillas: 0.0003. La ventaja supera la variabilidad de la calibración.
