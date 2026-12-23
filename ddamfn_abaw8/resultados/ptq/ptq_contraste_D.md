# PTQ (ptq_mse) frente a FP32 en el test, época 10

Test: 279749 fotogramas de 66 vídeos de origen. F1 PTQ = media de las semillas de calibración; ΔF1 = F1 PTQ − F1 FP32 sobre los mismos fotogramas. Memoria: informe del conversor (calibración 42).

| Modelo | Semilla | F1 FP32 | F1 PTQ por calibración | F1 PTQ | ΔF1 | Concordancia | Memoria | Avisos del conversor |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| ddamfn_affectnet8 | 42 | 0,3228 | 42: 0,3146; 43: 0,3142; 44: 0,3148 | 0,3146 | -0,0082 | 0,9065 | 7.15MB (90%) | 23 |
| ddamfn_affectnet8 | 43 | 0,3265 | 42: 0,3261; 43: 0,3266; 44: 0,3262 | 0,3263 | -0,0002 | 0,8974 | 7.15MB (90%) | 22 |
| ddamfn_affectnet8 | 44 | 0,3318 | 42: 0,3193; 43: 0,3188; 44: 0,3200 | 0,3194 | -0,0125 | 0,8997 | 7.15MB (90%) | 22 |
| ddamfn_affectnet8 | 45 | 0,3195 | 42: 0,3145; 43: 0,3154; 44: 0,3153 | 0,3150 | -0,0045 | 0,8995 | 7.15MB (90%) | 22 |
| ddamfn_affectnet8 | 46 | 0,3079 | 42: 0,3066; 43: 0,3059; 44: 0,3058 | 0,3061 | -0,0018 | 0,8998 | 7.15MB (90%) | 22 |
| ddamfn_scratch | 42 | 0,2175 | 42: 0,2213; 43: 0,2211; 44: 0,2211 | 0,2212 | 0,0037 | 0,9137 | 7.15MB (90%) | 0 |
| ddamfn_scratch | 43 | 0,2216 | 42: 0,2204; 43: 0,2205; 44: 0,2203 | 0,2204 | -0,0012 | 0,9313 | 7.15MB (90%) | 0 |
| ddamfn_scratch | 44 | 0,2198 | 42: 0,2149; 43: 0,2163; 44: 0,2160 | 0,2157 | -0,0041 | 0,9398 | 7.15MB (90%) | 0 |
| ddamfn_scratch | 45 | 0,2202 | 42: 0,2149; 43: 0,2155; 44: 0,2150 | 0,2151 | -0,0051 | 0,9498 | 7.15MB (90%) | 0 |
| ddamfn_scratch | 46 | 0,1984 | 42: 0,1985; 43: 0,1994; 44: 0,1993 | 0,1991 | 0,0007 | 0,9414 | 7.15MB (90%) | 0 |

## Por modelo (media ± desviación entre semillas de entrenamiento)

| Modelo | n | F1 FP32 | F1 PTQ | ΔF1 | IC 95 % ΔF1 (vídeos) | DT entre calibraciones | Concordancia | Exactitud FP32 → PTQ |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| ddamfn_affectnet8 | 5 | 0,3217 ± 0,0090 | 0,3163 ± 0,0074 | -0,0054 ± 0,0050 | [-0,0127; -0,0005] | 0,0004 | 0,9006 ± 0,0035 | 0,5123 ± 0,0057 → 0,5127 ± 0,0037 |
| ddamfn_scratch | 5 | 0,2155 ± 0,0097 | 0,2143 ± 0,0089 | -0,0012 ± 0,0036 | [-0,0031; 0,0005] | 0,0004 | 0,9352 ± 0,0137 | 0,3681 ± 0,0169 → 0,3678 ± 0,0174 |

## ddamfn_scratch − ddamfn_affectnet8 (emparejado por semilla)

| | Diferencia de F1 macro | IC 95 % (vídeos) |
| --- | ---: | --- |
| FP32 | -0,1062 ± 0,0049 | [-0,1622; -0,0504] |
| PTQ | -0,1020 ± 0,0055 | [-0,1572; -0,0452] |

ddamfn_scratch mejor tras la PTQ en 0 de 5 semillas; prueba t emparejada: t = -41,36, p = 0,000.
