"""Métricas comunes (solo numpy) para comparar FP32 y las variantes cuantizadas.

- F1 por clase y F1 macro a partir de la matriz de confusión (filas = real,
  columnas = predicción). Una clase sin soporte ni predicciones cuenta como F1 = 0,
  igual que scikit-learn con su valor por defecto de zero_division.
- Bootstrap por grupos (vídeo de origen) para el intervalo de confianza de
  ΔF1 macro emparejado: los fotogramas de un mismo vídeo están correlacionados,
  así que se remuestrean vídeos completos, no fotogramas.
"""
from __future__ import annotations

import numpy as np


def matriz_confusion(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.int64)
    if y.min(initial=0) < 0 or y.max(initial=0) >= k or p.min(initial=0) < 0 or p.max(initial=0) >= k:
        raise ValueError("Etiquetas o predicciones fuera de rango [0, k).")
    return np.bincount(y * k + p, minlength=k * k).reshape(k, k)


def _division_segura(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    return np.divide(num, den, out=np.zeros(np.broadcast(num, den).shape), where=den > 0)


def f1_macro_lote(cms: np.ndarray) -> np.ndarray:
    """F1 macro para un lote de matrices de confusión con forma (B, k, k)."""
    tp = np.diagonal(cms, axis1=1, axis2=2).astype(np.float64)
    fp = cms.sum(axis=1) - tp  # suma por columnas (predichos) menos aciertos
    fn = cms.sum(axis=2) - tp  # suma por filas (reales) menos aciertos
    return _division_segura(2 * tp, 2 * tp + fp + fn).mean(axis=1)


def metricas(y: np.ndarray, p: np.ndarray, k: int, nombres: list[str] | None = None) -> dict:
    cm = matriz_confusion(y, p, k)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    f1 = _division_segura(2 * tp, 2 * tp + fp + fn)
    nombres = nombres or [str(i) for i in range(k)]
    return {
        "n": int(cm.sum()),
        "f1_macro": float(f1.mean()),
        "exactitud": float(tp.sum() / max(cm.sum(), 1)),
        "por_clase": {
            nombres[i]: {
                "soporte": int(cm[i].sum()),
                "precision": float(_division_segura(tp[i], tp[i] + fp[i])),
                "exhaustividad": float(_division_segura(tp[i], tp[i] + fn[i])),
                "f1": float(f1[i]),
            }
            for i in range(k)
        },
        "matriz_confusion": cm.tolist(),
    }


def comparar_predicciones(y: np.ndarray, p_ref: np.ndarray, p_var: np.ndarray) -> dict:
    """Concordancia top-1 y cambios de acierto entre la referencia (FP32) y una variante."""
    acierto_ref = p_ref == y
    acierto_var = p_var == y
    return {
        "concordancia": float(np.mean(p_ref == p_var)),
        "n_discrepancias": int(np.sum(p_ref != p_var)),
        "ref_bien_var_mal": int(np.sum(acierto_ref & ~acierto_var)),
        "ref_mal_var_bien": int(np.sum(~acierto_ref & acierto_var)),
    }


def bootstrap_delta_f1(
    y: np.ndarray,
    p_ref: np.ndarray,
    p_var: np.ndarray,
    grupos: np.ndarray,
    k: int,
    n_boot: int = 2000,
    semilla: int = 42,
) -> dict:
    """IC del 95 % (percentiles) de ΔF1 macro = F1(variante) − F1(referencia).

    Se remuestrean grupos completos (vídeos de origen) con reemplazo y se
    recalculan ambas F1 sobre el mismo remuestreo (comparación emparejada).
    """
    y = np.asarray(y, dtype=np.int64)
    p_ref = np.asarray(p_ref, dtype=np.int64)
    p_var = np.asarray(p_var, dtype=np.int64)
    _, g_idx = np.unique(np.asarray(grupos), return_inverse=True)
    n_grupos = int(g_idx.max()) + 1

    # Matrices de confusión por grupo, aplanadas: (G, k*k)
    cm_ref = np.zeros((n_grupos, k * k), dtype=np.int64)
    cm_var = np.zeros((n_grupos, k * k), dtype=np.int64)
    np.add.at(cm_ref, (g_idx, y * k + p_ref), 1)
    np.add.at(cm_var, (g_idx, y * k + p_var), 1)

    rng = np.random.default_rng(semilla)
    elegidos = rng.integers(0, n_grupos, size=(n_boot, n_grupos))
    cuentas = np.zeros((n_boot, n_grupos), dtype=np.int64)
    np.add.at(cuentas, (np.repeat(np.arange(n_boot), n_grupos), elegidos.ravel()), 1)

    f1_ref = f1_macro_lote((cuentas @ cm_ref).reshape(n_boot, k, k))
    f1_var = f1_macro_lote((cuentas @ cm_var).reshape(n_boot, k, k))
    delta = f1_var - f1_ref

    punto = f1_macro_lote(cm_var.sum(0).reshape(1, k, k))[0] - f1_macro_lote(cm_ref.sum(0).reshape(1, k, k))[0]
    return {
        "delta_f1_macro": float(punto),
        "ic95_inf": float(np.percentile(delta, 2.5)),
        "ic95_sup": float(np.percentile(delta, 97.5)),
        "n_grupos": n_grupos,
        "n_boot": n_boot,
        "semilla": semilla,
    }
