# ptq_mse_s42 en el IMX500: resumen

Subconjunto fijo del test (mismos fotogramas para todos los modelos; mismos bytes para los que tienen la misma resolución de entrada). Su F1 no es comparable con el del test completo. IC 95 % por bootstrap de vídeos de origen.

| Medida | EfficientFace | MobileNetV2 | EfficientFace (AffectNet-8) | DDAMFN (AffectNet-8) | DDAMFN (AffectNet-8), mp_w50_gptq_s42 |
|---|---|---|---|---|---|
| Fotogramas del subconjunto | 2728 | 2728 | 2728 | 2728 | 2728 |
| Entrada | 160 × 160 | 160 × 160 | 160 × 160 | 112 × 112 | 112 × 112 |
| F1 macro en el sensor (ejecución principal) | 0,1623 | 0,2142 | 0,2199 | 0,2934 | 0,3105 |
| F1 macro FP32 / ptq_torch / ptq_onnx en el PC (subconjunto) | 0,1660 / 0,1607 / 0,1606 | 0,2144 / 0,2148 / 0,2134 | 0,2285 / 0,2248 / 0,2256 | 0,3000 / 0,2917 / 0,2945 | 0,3000 / 0,3124 / 0,3078 |
| ΔF1 sensor − FP32 [IC 95 %] | -0,0037 [-0,0113; +0,0039] | -0,0002 [-0,0103; +0,0087] | -0,0086 [-0,0172; +0,0018] | -0,0066 [-0,0257; +0,0126] | +0,0106 [-0,0162; +0,0363] |
| Concordancia con FP32 / ptq_torch / ptq_onnx | 0,8959 / 0,9164 / 0,9164 | 0,9300 / 0,9348 / 0,9318 | 0,9490 / 0,9619 / 0,9626 | 0,9058 / 0,9201 / 0,9230 | 0,8061 / 0,9227 / 0,9230 |
| Diferencia máxima de logits frente al ONNX | 3,000 | 6,250 | 5,500 | 5,500 | 2,500 |
| Repetibilidad: fotogramas con logits distintos entre ejecuciones | 1 de 2728 | 6 de 2728 | 4 de 2728 | 5 de 2728 | 0 de 2728 |
| dnn_ms en la inyección: mediana / p95 | 3,53 / 3,99 | 3,52 / 3,97 | 3,52 / 3,98 | 17,56 / 18,01 | 17,56 / 18,00 |
| En vivo: dnn_ms mediana (rango entre ejecuciones) | 3,53–3,53 | 3,53–3,53 | 3,53–3,53 | 17,55–17,55 | 17,55–17,55 |
| En vivo: dsp_ms mediana (rango entre ejecuciones) | 2,45 | 2,66 | 2,45 | 16,04 | 16,12 |
| En vivo: salidas por segundo (rango) | 12,00 | 12,00 | 12,00 | 12,00 | 12,00 |
| En vivo a 30 fps: salidas por segundo (rango) | 30,01 | 30,01–30,02 | 30,01 | 15,01 | 15,01 |
| En vivo a otros fps pedidos: salidas por segundo (rango) | — | — | — | 18: 18,00; 20: 20,01; 22: 22,01; 25: 12,50; 29: 14,51 | 22: 22,01; 25: 12,50–12,51 |
| Ejecuciones en vivo / FrameRate pedido | 3 / 12.0 | 3 / 12.0 | 3 / 12.0 | 3 / 12.0 | 3 / 12.0 |
| Memoria según el conversor | 1.87MB de 8.00MB | 3.11MB de 8.00MB | 1.87MB de 8.00MB | 7.15MB de 8.00MB | 4.93MB de 8.00MB |
| SHA-256 de network.rpk | 4f9d26e6d5754817… | 162a299b079699e3… | 4c63f69a11afe2f3… | 7895c8bc98f2af4a… | b76feda00d5c0257… |

Contraste A, diferencia entre modelos (MobileNetV2 − EfficientFace, una semilla de entrenamiento): sensor +0,0519 [+0,0240; +0,0792]; FP32 en el subconjunto +0,0484 [+0,0196; +0,0773]; ptq_torch +0,0542 [+0,0272; +0,0806].

Contraste B, diferencia entre modelos (DDAMFN (AffectNet-8) − EfficientFace (AffectNet-8), una semilla de entrenamiento): sensor +0,0735 [+0,0330; +0,1145]; FP32 en el subconjunto +0,0715 [+0,0309; +0,1121]; ptq_torch +0,0669 [+0,0294; +0,1043].

Contraste C, diferencia entre modelos (EfficientFace (AffectNet-8) − EfficientFace, una semilla de entrenamiento): sensor +0,0575 [+0,0264; +0,0908]; FP32 en el subconjunto +0,0625 [+0,0283; +0,0981]; ptq_torch +0,0641 [+0,0320; +0,0990].

Diferencia entre variantes del mismo modelo (DDAMFN (AffectNet-8), mp_w50_gptq_s42 − DDAMFN (AffectNet-8)): sensor +0,0171 [-0,0068; +0,0405]; ptq_torch +0,0207 [-0,0032; +0,0438].
