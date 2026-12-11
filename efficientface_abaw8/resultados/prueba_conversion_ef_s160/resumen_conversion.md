# Prueba temprana de conversión (EfficientFace, cabeza de 8 clases, pesos imagenet)

MCT 2.5.1, TPC 4.0, conversor 3.18.2. Calibración: aleatoria_uint8. Cabeza sin entrenar: no se evalúa exactitud.

| Entrada | Conversor (código) | Cabe | Memoria usada | Utilización | Modelo | Ejecución | Coste entrada persistente | Entrada = piloto (uint8, 1/256, 0) | Salida = N | Líneas marcadas |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| 160×160 | 0 | True | 1.87MB | 24% | 1.51MB | 371.00KB | 79.00KB | True | True | 22 |

Las líneas marcadas del registro del conversor (palabras como unsupported, error o warning) están en `resumen_conversion.json` y en `s<tamaño>/conversion.log`. Revísalas a mano: que haya una línea marcada no implica un fallo.
