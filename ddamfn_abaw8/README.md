# DDAMFN en el IMX500

Tercera arquitectura de la comparación. Es el modelo por fotograma que usó el equipo de la UOC en el reto ABAW8
(Cabacas-Maso et al., repositorio `josep-cm/8th_ABAW`): DDAMFN (Zhang et al., 2023), con red troncal
MixedFeatureNet y dos cabezas de atención por coordenadas. La entrada es fija, de 112 × 112. El protocolo de la
comparación ampliada está en `PROTOCOLO_comparacion_ampliada.md`.

**Código de terceros.** Ni `simon20010923/DDAMFN` ni `josep-cm/8th_ABAW` publican licencia. Por eso su
código y sus pesos no se copian en este repositorio. Se usa un clon local, fuera del repositorio, y aquí
solo se guarda lo propio: las adaptaciones (`modelo_ddamfn.py`), el entrenamiento y las pruebas.

**Seguridad.** Los checkpoints se cargan con `torch.load(..., weights_only=True)`, que no ejecuta código.
`pretrained/MFN_msceleb.pth` (un modelo completo serializado con pickle) no se carga nunca.

| Archivo | Qué hace |
| --- | --- |
| `modelo_ddamfn.py` | Importa DDAMFN desde el clon y carga los pesos de forma segura. `ClasificadorDDAMFN` es el modelo que se entrena (grafo original). `preparar_para_imx500()` aplica, solo al cuantizar, la versión que acepta el conversor (exacta en FP32). Pliega la normalización en la primera convolución (entrada u/256). |
| `entrenar_fp32_ddamfn.py` | Entrenamiento FP32 con la receta común. Derivado de `entrenar_fp32_efficientface.py`; solo cambian el modelo, la entrada (112) y los pesos iniciales (`--init affectnet8` o `scratch`). |
| `lanzar_semillas_ddamfn.sh` | Lanza las semillas con los mismos argumentos que los otros modelos y comprueba que el código (incluido el de DDAMFN) no cambia entre semillas. |
| `prueba_conversion_ddamfn.py` | Prueba de viabilidad (14/12/2026): equivalencia con el código original, trazado, `ptq_mse` y `imxconv-pt` para dos versiones del grafo. `--diagnostico` registra la memoria. |
| `PROTOCOLO_comparacion_ampliada.md` | Versiones, receta, diferencias declaradas, contrastes y alcance, fijados antes de entrenar. |
| `modelo_facial.py`, `metricas.py`, `abaw.py` | Copias idénticas de los módulos comunes de `tfm_facial_imx500`. |

La época final, la exportación y la PTQ usan los scripts de `../efficientface_abaw8` (`evaluar_epoca_final.py`,
`exportar_epoca_final.py`, `cuantizar_modelo.py` y `lanzar_ptq.sh`), que reconocen DDAMFN por el checkpoint.

## Ejecución (WSL, entorno del piloto)

```bash
source ~/venvs/imx/bin/activate
git clone https://github.com/simon20010923/DDAMFN ~/DDAMFN          # fuera del repositorio del TFM
cd "/mnt/e/Estudios/Master UOC/TFM/ddamfn_abaw8"

# 1. Entrenamiento FP32 (5 semillas de cada versión)
bash lanzar_semillas_ddamfn.sh 42 43 44 45 46                     # AffectNet-8 (principal)
INIT=scratch bash lanzar_semillas_ddamfn.sh 42 43 44 45 46        # desde cero (control)

# 2. Época final (las dos versiones juntas: comparten la entrada de 112)
cd ../efficientface_abaw8
python evaluar_epoca_final.py --runs ../ddamfn_abaw8/resultados/fp32_ddamfn_*_s4[2-6] \
    --partitions "$particiones" --expr-root "$expr" \
    --images "$recortes/cropped_aligned" "$recortes/cropped_aligned_new_50_vids" \
    --output ../ddamfn_abaw8/resultados/evaluacion_epoca_final

# 3. PTQ (antes, más memoria para WSL en .wslconfig)
bash lanzar_ptq.sh prueba_nuevas       # prueba corta con la semilla 42
bash lanzar_ptq.sh fase1_nuevas        # ptq_mse × calibraciones 42–44
```

La prueba de viabilidad se lanzó así:

```bash
python prueba_conversion_ddamfn.py --ddamfn-repo ~/DDAMFN \
    --checkpoint ~/DDAMFN/DDAMFN++/checkpoints_ver2.0/affecnet8_epoch25_acc0.6469.pth \
    --labels ../tfm_facial_imx500/datos_abaw_v2/labels.txt --variantes estandar --diagnostico \
    --output resultados/prueba_conversion_ddamfn_estandar
```
