# Protocolo de la comparación ampliada (fijado el 14/12/2026)

[BORRADOR IA] Redactado con asistencia de IA a partir de las decisiones de la sesión del 14/12/2026. Revisar
antes de darlo por bueno.

Se fija **antes de entrenar ninguna de las versiones nuevas** y antes de ver ningún resultado suyo.
Cualquier desviación se anota con fecha en `estado_tfm.md`. Conviene publicarlo en el repositorio antes de
lanzar la primera semilla: el commit deja constancia de la fecha.

## 1. Versiones

| Versión | Pesos iniciales | Entrada | Estado |
|---|---|---|---|
| MobileNetV2 | ImageNet (TorchVision IMAGENET1K_V1) | 160 × 160 | Hecha (5 semillas, PTQ, sensor) |
| EfficientFace | ImageNet (ShuffleNetV2 1.0×) | 160 × 160 | Hecha (5 semillas, PTQ, sensor) |
| EfficientFace (AffectNet-8) | Modelo de los autores entrenado en AffectNet-8 | 160 × 160 | Nueva |
| DDAMFN (AffectNet-8) | Modelo de los autores entrenado en AffectNet-8 | 112 × 112 | Nueva (principal) |
| DDAMFN (desde cero) | Ninguno | 112 × 112 | Nueva (control) |

Pesos de terceros:
- EfficientFace: `EfficientFace_Trained_on_AffectNet8.pth.tar` (repositorio zengqunzhao/EfficientFace, commit
  8d195375fb6a). SHA-256 `d710f8079b3fa9f574bc9b56bb900b92fbad4d0a83dda859db26b20a588699b1`.
- DDAMFN: `affecnet8_epoch25_acc0.6469.pth` (simon20010923/DDAMFN, carpeta DDAMFN++, commit
  cebfe5c5969b7d1fd64ecd775e318d3834ca76bb). SHA-256
  `5584ddf6140e2aafbc9c40d79e1e8e4b84ca71794e1be0ed0a09b135936edbfd`.
- Los dos se leen con `weights_only=True`. No se carga ningún fichero que ejecute código al abrirse
  (`MFN_msceleb.pth`).

## 2. Lo que es igual para todas las versiones

- **Datos:** `particiones.json` (semilla 42), muestreo de 1 de cada 10 fotogramas por vídeo y época con fases
  por semilla, validación propia (1 de cada 5) y test = validación oficial (279.749 fotogramas). 8 clases.
- **Receta:** AdamW, 10⁻³ en los módulos sin pesos previos y 2·10⁻⁴ en los preentrenados, decaimiento de
  pesos 0,01, una época de calentamiento y decaimiento coseno, lote de 128, 10 épocas sin parada temprana,
  primera época con lo preentrenado congelado (salvo desde cero), entropía cruzada con pesos 1/√soporte,
  el mismo aumento de datos y precisión mixta en el entrenamiento; FP32 sin TF32 en la evaluación.
- **Módulos nuevos:** los que no tienen pesos previos. Con los modelos de AffectNet-8, solo la capa final, que
  se sustituye porque las clases no coinciden (AffectNet-8 tiene Contempt; ABAW, Other). Desde cero, todos.
- **Entrada:** u/256 (rejilla del IMX500), con la normalización de los pesos iniciales plegada en la primera
  convolución (ImageNet para DDAMFN, la de AffectNet de los autores para EfficientFace). Desde cero, sin
  normalización.
- **Semillas de entrenamiento:** 42, 43, 44, 45 y 46 en las tres versiones nuevas.
- **Selección de época:** la 10 (fija) como regla principal; la mejor de validación, como sensibilidad.
- **PTQ:** `ptq_mse` (W8A8, MSE, z = 16), MCT 2.5.1, TPC 4.0, conversor 3.18.2, calibraciones 42, 43 y 44
  con 1.024 fotogramas de entrenamiento en lotes de 32. Sin fase 2 en las versiones nuevas (asimetría
  declarada).
- **Sin ajuste de hiperparámetros** para ninguna versión. Si una ejecución falla por causas ajenas (por ejemplo,
  un error de CUDA), se repite desde cero y se conserva la carpeta fallida, como con MobileNetV2 s46.

## 3. Diferencias que no se pueden igualar (se declaran)

- **Resolución:** DDAMFN solo admite 112 × 112 (la convolución final de 7 × 7 necesita mapas de 7 × 7). Los
  recortes de Aff-Wild2 son de 112 × 112 (`datos_abaw_v2/resumen.md`), así que los 160 × 160 de los otros
  modelos son una ampliación: la información de entrada es la misma; cambian el cómputo y la memoria.
- **Preentrenamiento en FER:** los dos modelos de AffectNet-8 los entrenaron sus autores con recetas propias
  (EfficientFace con LDG; DDAMFN con SAM y pérdida de atención) y a su resolución (224 y 112). Ambos parten de
  MS-Celeb-1M. Desde ahí, siguen la receta común.
- **Métodos de entrenamiento originales:** no se usan (LDG; SAM, pérdida de atención, muestreador balanceado,
  RandomAffine, RandomErasing), igual que el 04/12 con EfficientFace.
- **Grafo de DDAMFN en el IMX500:** el conversor 3.18.2 rechaza PReLU (`[USOP] unsupported ops: PRelu`). Se
  entrena el grafo original y, solo al cuantizar, se sustituye por una versión exacta en FP32 (PReLU como ReLU
  más dos convoluciones 1 × 1 en profundidad; máximo como a + relu(b − a); Hardswish; ampliación por vecino más
  próximo en las cabezas). La PTQ registra la diferencia máxima de logits entre las dos versiones.

## 4. Contrastes principales

Se fijan cuatro. En la métrica principal (F1 macro del test en FP32, época 10) se corrigen con Holm:

| | Contraste | Qué aísla |
|---|---|---|
| A | MobileNetV2 frente a EfficientFace (ImageNet) | Arquitectura (ya calculado el 08/12) |
| B | EfficientFace frente a DDAMFN (AffectNet-8) | Arquitectura con el mismo preentrenamiento |
| C | EfficientFace (AffectNet-8) frente a EfficientFace (ImageNet) | Preentrenamiento en FER, misma arquitectura |
| D | DDAMFN (AffectNet-8) frente a DDAMFN (desde cero) | Control del preentrenamiento en DDAMFN |

En cada contraste: diferencia emparejada por semilla, IC 95 % por bootstrap de vídeos de origen
(`comparar_modelos.py`). Además, sin corrección y como descriptivos: ΔF1 FP32 → PTQ, concordancia, F1 por
clase, matriz de confusión y memoria en el IMX500. Los cruces que mezclan arquitectura y preentrenamiento (por
ejemplo, MobileNetV2 frente a DDAMFN) solo se presentan de forma descriptiva.

## 5. Sensor (IMX500)

- DDAMFN (AffectNet-8), semilla 42, `ptq_mse` con calibración 42: obligatorio. Los mismos 2.728 fotogramas,
  preparados a 112 × 112 con la misma cadena de redimensionado; dos ejecuciones con la 01 como principal; vivo
  a 12 y 30 fps.
- EfficientFace (AffectNet-8), semilla 42: opcional (mismos tensores a 160 que ya están en la Pi).
- DDAMFN (desde cero): no va al sensor.
- La semilla 42 se fija de antemano, como en las versiones anteriores.

## 6. Resultados de la prueba de viabilidad de DDAMFN (14/12/2026)

`ddamfn_abaw8/resultados/prueba_conversion_ddamfn_{nativa,estandar}` (pesos de AffectNet-8 sin entrenar en
ABAW, calibración aleatoria de 1.024 en lotes de 32):
- Adaptación para torch.fx exacta (máx. dif. de logits 0 en la versión nativa y 4,5·10⁻⁶ en la estándar).
- Versión nativa: el conversor falla por PReLU. Versión estándar: conversión correcta, cabe en el chip.
- Memoria del IMX500: 6.235.680 B de coeficientes + 1.267.840 B de ejecución = 7.503.520 B (7,156 MiB), el
  89,45 % de 8.388.480 B. Referencias con la misma medida: EfficientFace 23,40 %; MobileNetV2 38,90 %.
- 22 avisos de rango dinámico subóptimo en convoluciones (revisar con los pesos entrenados).
- MCT: unos 16 min por calibración; pico de unos 7,5 GiB de RAM más 1,8 GiB de swap. Antes de la PTQ real se
  amplía la memoria de WSL (`.wslconfig`).

## 7. Riesgos

- Dos versiones dependen de pesos derivados de MS-Celeb-1M, que la decisión del 04/12 evitaba: se trata como
  condición secundaria y se declara en el apartado de ética (CCEG).
- Licencias de los pesos y del código de terceros: a cargo del tutor/a (decisión del 11/11). El código de
  DDAMFN no se copia en el repositorio público.
- Margen de memoria del IMX500 de DDAMFN (≈ 10 %): impide ampliar la entrada o el modelo.
