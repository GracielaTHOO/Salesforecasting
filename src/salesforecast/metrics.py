"""Métriques d'erreur et intervalle de confiance par bootstrap apparié."""

from __future__ import annotations

import numpy as np


def wape(y_true, y_pred) -> float:
    """Weighted Absolute Percentage Error = somme |erreur| / somme |réel|.

    Robuste aux séries à faible volume (contrairement au MAPE, pas de division
    par des zéros jour par jour). Renvoie NaN si le réel est entièrement nul.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true).sum()
    return float("nan") if denom == 0 else float(np.abs(y_true - y_pred).sum() / denom)


def bias(y_true, y_pred) -> float:
    """Biais signé relatif = somme (prévu - réel) / somme |réel|.

    > 0 : sur-prévision (surstock), < 0 : sous-prévision (rupture).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true).sum()
    return float("nan") if denom == 0 else float((y_pred - y_true).sum() / denom)


def rmse(y_true, y_pred) -> float:
    """Racine de l'erreur quadratique moyenne. Contrairement au WAPE (minimisé par
    la médiane, souvent 0 pour une demande intermittente), le RMSE récompense une
    prévision de la moyenne, ce qu'il faut pour dimensionner un stock."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def paired_bootstrap_wape(
    y_true: np.ndarray,
    pred_model: np.ndarray,
    pred_baseline: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    chunk: int = 100,
) -> dict:
    """IC à 95 % du gain relatif de WAPE (1 - WAPE_modèle / WAPE_baseline).

    Les entrées sont des matrices (n_series, horizon). Le dénominateur du WAPE
    (somme du réel) est le même pour les deux modèles, donc le gain relatif ne
    dépend que du rapport des erreurs absolues. On ré-échantillonne les
    *séries* avec remise (bootstrap apparié : le même tirage sert au modèle et à
    la baseline), ce qui respecte la corrélation entre les jours d'une même série.
    """
    y_true = np.asarray(y_true, dtype=float)
    err_m = np.abs(y_true - np.asarray(pred_model, dtype=float)).sum(axis=1)
    err_b = np.abs(y_true - np.asarray(pred_baseline, dtype=float)).sum(axis=1)
    n = y_true.shape[0]

    rng = np.random.default_rng(seed)
    gains = []
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(b, n))
        gains.append(1.0 - err_m[idx].sum(axis=1) / err_b[idx].sum(axis=1))
    gains = np.concatenate(gains)
    point = 1.0 - err_m.sum() / err_b.sum()
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return {"gain": float(point), "ic95_bas": float(lo), "ic95_haut": float(hi), "n_boot": n_boot}
