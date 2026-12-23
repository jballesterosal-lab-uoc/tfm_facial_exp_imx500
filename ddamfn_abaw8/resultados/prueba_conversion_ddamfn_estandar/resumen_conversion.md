# Prueba de viabilidad de DDAMFN en el IMX500 (112×112, cabeza de 8 clases)

Pesos: `affecnet8_epoch25_acc0.6469.pth` (SHA-256 `5584ddf6140e2aaf…`, 8 clases en el checkpoint). MCT 2.5.1, TPC 4.0, ptq_mse (MSE, z = 16), conversor 3.18.2. Calibración: aleatoria_uint8 (1024 en lotes de 32). No se evalúa exactitud en ABAW.

| Variante | Etapa alcanzada | Adaptado: máx. dif. | Plegado: máx. dif. / argmax | Parám. grafo | FP32 vs ONNX (argmax) | Conversor (código) | Cabe | Memoria usada | Utilización | Modelo | Ejecución | Entrada = piloto | Salida = N | Líneas marcadas |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| estandar | completa | 4.5e-06 | 0.102 / 0.972 | 4116880 | 0.844 | 0 | True | 7.15MB | 90% | 5.94MB | 1.21MB | True | True | 22 |

«Etapa alcanzada» es la última etapa iniciada; «completa» significa que el conversor terminó con código 0 y dejó el informe de memoria. La diferencia del plegado no es cero por el relleno de ceros de la primera convolución (afecta a los píxeles del borde), igual que en las otras arquitecturas.

Las líneas marcadas del registro del conversor están en `resumen_conversion.json` y en `<variante>/conversion.log`. Revísalas a mano: que haya una línea marcada no implica un fallo.
