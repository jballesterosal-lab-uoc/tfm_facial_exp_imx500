# Comparación FP32 frente a variantes cuantizadas

### Validación propia (n = 18.262 fotogramas, 31 vídeos de origen)

FP32: F1 macro 0.2280 · exactitud 0.4393

| Variante | Semillas | F1 macro (media ± DT) | ΔF1 (media ± DT) | IC 95 % ΔF1 (semilla principal) | Concordancia con FP32 | Pesos teóricos (MB) | Bits de pesos (principal) |
|---|---|---|---|---|---|---|---|
| ptq_mse | 3 | 0.2301 ± 0.0010 | 0.0020 ± 0.0010 | [-0.0027, +0.0074] | 92.39 % | 2.200 | 8 b: 2.20 M |
| ptq_minmax | 1 | 0.2228 ± — | -0.0052 ± — | [-0.0089, +0.0024] | 88.79 % | 2.200 | 8 b: 2.20 M |
| ptq_kl | 1 | 0.0515 ± — | -0.1766 ± — | [-0.1976, -0.1202] | 20.99 % | 2.200 | 8 b: 2.20 M |
| gptq | 1 | 0.2296 ± — | 0.0016 ± — | [-0.0040, +0.0099] | 90.82 % | 2.200 | 8 b: 2.20 M |
| mp_w75 | 1 | 0.2304 ± — | 0.0024 ± — | [-0.0056, +0.0070] | 90.23 % | 1.611 | 4 b: 1.18 M, 8 b: 1.02 M |
| mp_w50 | 1 | 0.2329 ± — | 0.0048 ± — | [-0.0080, +0.0141] | 85.81 % | 1.098 | 2 b: 0.41 M, 4 b: 1.59 M, 8 b: 0.20 M |
| mp_w50_gptq | 1 | 0.2346 ± — | 0.0066 ± — | [-0.0302, +0.0226] | 80.04 % | 1.098 | 2 b: 0.41 M, 4 b: 1.59 M, 8 b: 0.20 M |

### Test del TFM (n = 279.749 fotogramas, 66 vídeos de origen)

FP32: F1 macro 0.2157 · exactitud 0.4104

| Variante | Semillas | F1 macro (media ± DT) | ΔF1 (media ± DT) | IC 95 % ΔF1 (semilla principal) | Concordancia con FP32 | Pesos teóricos (MB) | Bits de pesos (principal) |
|---|---|---|---|---|---|---|---|
| ptq_mse | 3 | 0.2138 ± 0.0004 | -0.0019 ± 0.0004 | [-0.0058, +0.0012] | 93.24 % | 2.200 | 8 b: 2.20 M |
| ptq_minmax | 1 | 0.2126 ± — | -0.0030 ± — | [-0.0075, +0.0021] | 88.70 % | 2.200 | 8 b: 2.20 M |
| ptq_kl | 1 | 0.0689 ± — | -0.1468 ± — | [-0.1823, -0.1027] | 28.73 % | 2.200 | 8 b: 2.20 M |
| gptq | 1 | 0.2096 ± — | -0.0061 ± — | [-0.0115, -0.0009] | 91.16 % | 2.200 | 8 b: 2.20 M |
| mp_w75 | 1 | 0.2076 ± — | -0.0080 ± — | [-0.0143, +0.0002] | 90.21 % | 1.611 | 4 b: 1.18 M, 8 b: 1.02 M |
| mp_w50 | 1 | 0.2079 ± — | -0.0078 ± — | [-0.0170, +0.0011] | 85.48 % | 1.098 | 2 b: 0.41 M, 4 b: 1.59 M, 8 b: 0.20 M |
| mp_w50_gptq | 1 | 0.2130 ± — | -0.0026 ± — | [-0.0162, +0.0140] | 79.62 % | 1.098 | 2 b: 0.41 M, 4 b: 1.59 M, 8 b: 0.20 M |

## Selección para el sensor (con validación, no con test)

Variante con mayor F1 macro medio en VALIDACIÓN: **mp_w50_gptq** (0.2346 ± —). Ventaja sobre ptq_mse: +0.0046; DT entre semillas: 0.0010. La ventaja supera la variabilidad de la calibración.
