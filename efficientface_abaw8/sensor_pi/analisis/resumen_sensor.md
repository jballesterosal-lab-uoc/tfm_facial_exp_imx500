# ptq_mse_s42 en el IMX500: resumen

Subconjunto fijo del test (mismos fotogramas y bytes para los dos modelos). Su F1 no es comparable con el del test completo. IC 95 % por bootstrap de vídeos de origen.

| Medida | EfficientFace | MobileNetV2 |
|---|---|---|
| Fotogramas del subconjunto | 2728 | 2728 |
| F1 macro en el sensor (ejecución principal) | 0,1623 | 0,2142 |
| F1 macro FP32 / ptq_torch / ptq_onnx en el PC (subconjunto) | 0,1660 / 0,1607 / 0,1606 | 0,2144 / 0,2148 / 0,2134 |
| ΔF1 sensor − FP32 [IC 95 %] | -0,0037 [-0,0113; +0,0039] | -0,0002 [-0,0103; +0,0087] |
| Concordancia con FP32 / ptq_torch / ptq_onnx | 0,8959 / 0,9164 / 0,9164 | 0,9300 / 0,9348 / 0,9318 |
| Diferencia máxima de logits frente al ONNX | 3,000 | 6,250 |
| Repetibilidad: fotogramas con logits distintos entre ejecuciones | 1 de 2728 | 6 de 2728 |
| dnn_ms en la inyección: mediana / p95 | 3,53 / 3,99 | 3,52 / 3,97 |
| En vivo: dnn_ms mediana (rango entre ejecuciones) | 3,53–3,53 | 3,53–3,53 |
| En vivo: salidas por segundo (rango) | 12,00 | 12,00 |
| Ejecuciones en vivo / FrameRate pedido | 3 / 12.0 | 3 / 12.0 |
| Memoria según el conversor | 1.87MB de 8.00MB | 3.11MB de 8.00MB |
| SHA-256 de network.rpk | 4f9d26e6d5754817… | 162a299b079699e3… |

Diferencia entre modelos (MobileNetV2 − EfficientFace, una semilla de entrenamiento): sensor +0,0519 [+0,0240; +0,0792]; FP32 en el subconjunto +0,0484 [+0,0196; +0,0773]; ptq_torch +0,0542 [+0,0272; +0,0806].
