# Prueba temprana de conversión (MobileNetV2, cabeza de 8 clases)

MCT 2.5.1, TPC 4.0, conversor 3.18.2. Calibración: aleatoria_uint8. Cabeza sin entrenar: no se evalúa exactitud.

| Entrada | Conversor (código) | Cabe | Memoria usada | Utilización | Modelo | Ejecución | Coste entrada persistente | Entrada = piloto (uint8, 1/256, 0) | Salida = N | Líneas marcadas |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| 160×160 | 0 | True | 3.11MB | 39% | 2.29MB | 841.09KB | 79.00KB | True | True | 0 |

Las líneas marcadas del registro del conversor (palabras como unsupported, error o warning) están en `resumen_conversion.json` y en `s<tamaño>/conversion.log`. Revísalas a mano: que haya una línea marcada no implica un fallo.
