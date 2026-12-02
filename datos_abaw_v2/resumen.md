# Inventario de ABAW 8th, tarea EXPR (configuración básica)

Generado el 2026-11-24T12:26:34+00:00 por `preparar_abaw.py`. Semilla de la partición: 42. Validación propia: pliegue 0 de StratifiedGroupKFold con 7 pliegues (13,3 % de los vídeos de origen elegibles de entrenamiento). Desfase línea→fotograma: 1.

Fotograma **útil**: etiqueta válida (0–7) y recorte de cara disponible. Los fotogramas con −1 (sin etiqueta), con valores no válidos o sin recorte se excluyen del entrenamiento y de la evaluación.

## Clases

| Índice | Clase |
| ---: | --- |
| 0 | Neutral |
| 1 | Anger |
| 2 | Disgust |
| 3 | Fear |
| 4 | Happiness |
| 5 | Sadness |
| 6 | Surprise |
| 7 | Other |

## Vídeos y fotogramas por partición

| Partición | Vídeos | Vídeos de origen | Líneas anotadas | Sin etiqueta (−1) | No válidas | Etiqueta válida | Válidas sin recorte | Útiles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Entrenamiento (propio) | 211 | 202 | 910 799 | 426 363 | 0 | 484 436 | 9 743 | 474 693 |
| Validación propia | 31 | 31 | 173 478 | 81 647 | 0 | 91 831 | 393 | 91 438 |
| Test (validación oficial) | 70 | 66 | 453 535 | 169 305 | 0 | 284 230 | 4 481 | 279 749 |
| Train_Set original | 248 | 237 | 1 110 367 | 513 006 | 0 | 597 361 | 10 402 | 586 959 |

## Soporte por clase (etiquetas válidas, con o sin recorte)

| Clase | Train_Set original | Entrenamiento | Validación propia | Test |
| --- | ---: | ---: | ---: | ---: |
| Neutral | 180 227 | 152 340 | 25 116 | 83 176 |
| Anger | 17 153 | 14 349 | 1 761 | 6 127 |
| Disgust | 10 978 | 5 699 | 792 | 5 322 |
| Fear | 9 110 | 7 575 | 1 535 | 8 473 |
| Happiness | 97 302 | 77 447 | 12 701 | 34 941 |
| Sadness | 80 671 | 54 305 | 22 615 | 25 594 |
| Surprise | 32 033 | 26 678 | 3 467 | 12 338 |
| Other | 169 887 | 146 043 | 23 844 | 108 259 |

## Soporte por clase (fotogramas útiles)

| Clase | Entrenamiento (propio) | Validación propia | Test (validación oficial) |
| --- | ---: | ---: | ---: |
| Neutral | 149 791 (31,6 %; 172 vídeos) | 24 943 (27,3 %; 26 vídeos) | 82 219 (29,4 %; 58 vídeos) |
| Anger | 13 778 (2,9 %; 22 vídeos) | 1 752 (1,9 %; 5 vídeos) | 6 126 (2,2 %; 14 vídeos) |
| Disgust | 5 696 (1,2 %; 14 vídeos) | 792 (0,9 %; 4 vídeos) | 4 899 (1,8 %; 12 vídeos) |
| Fear | 7 545 (1,6 %; 13 vídeos) | 1 535 (1,7 %; 1 vídeo) | 8 408 (3,0 %; 10 vídeos) |
| Happiness | 75 922 (16,0 %; 138 vídeos) | 12 634 (13,8 %; 22 vídeos) | 34 348 (12,3 %; 48 vídeos) |
| Sadness | 53 525 (11,3 %; 30 vídeos) | 22 599 (24,7 %; 1 vídeo) | 25 091 (9,0 %; 17 vídeos) |
| Surprise | 26 286 (5,5 %; 63 vídeos) | 3 467 (3,8 %; 6 vídeos) | 12 214 (4,4 %; 27 vídeos) |
| Other | 142 150 (29,9 %; 94 vídeos) | 23 716 (25,9 %; 16 vídeos) | 106 444 (38,0 %; 45 vídeos) |
| **Total** | 474 693 | 91 438 | 279 749 |

Desbalance:
- Entrenamiento (propio): clase mayoritaria / minoritaria = 26,3
- Validación propia: clase mayoritaria / minoritaria = 31,5
- Test (validación oficial): clase mayoritaria / minoritaria = 21,7

## Avisos

- Cabeceras sin la última clase (Other): 10-60-1280x720_right, video2_left. Se conservan los índices de las clases declaradas.
- Vídeos de origen compartidos con el test: 122-60-1920x1080, 135-24-1920x1080, 28-30-1280x720, 6-30-1920x1080. Se conserva la validación oficial completa y se excluyen del Train_Set los siguientes vídeos: 122-60-1920x1080-1, 135-24-1920x1080_right, 28-30-1280x720-1, 28-30-1280x720-3, 28-30-1280x720-4, 6-30-1920x1080_left.
- Información: 594 vídeos con recortes; 277 sin anotación EXPR (no se usan en esta tarea).

Tamaño de los recortes (muestra de 2 imágenes por vídeo): 112x112 (624)
