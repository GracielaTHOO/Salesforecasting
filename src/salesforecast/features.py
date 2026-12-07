"""Features de séries temporelles calculées sur des matrices (n_series, n_days).

Règle anti-fuite : pour prévoir le jour j avec un horizon maximal H (ici 28
jours), une feature de ventes ne peut utiliser que des jours <= j - H. On
appelle ce décalage `gap`. Avec gap = 28, le modèle prévoit les 28 jours du
holdout en une seule fois, sans jamais voir une vente du holdout.

Le script d'origine (v0) utilisait lag_7 et des moyennes mobiles se terminant
la veille : sur un holdout de 28 jours, cela revient à lire les ventes réelles
du holdout (prévision à J+1, pas à 28 jours). `gap=1` reproduit ce cas, à
titre de comparaison uniquement.
"""

from __future__ import annotations

import numpy as np


def shift(X: np.ndarray, k: int) -> np.ndarray:
    """out[:, j] = X[:, j - k] (NaN pour j < k)."""
    out = np.full(X.shape, np.nan, dtype=np.float32)
    if k == 0:
        out[:] = X
    elif k < X.shape[1]:
        out[:, k:] = X[:, :-k]
    return out


def _window_sums(X: np.ndarray, window: int) -> np.ndarray:
    """Somme glissante sur [j - window + 1, j] (NaN tant que la fenêtre n'est pas pleine)."""
    n_days = X.shape[1]
    cs = np.zeros((X.shape[0], n_days + 1), dtype=np.float64)
    np.cumsum(X, axis=1, dtype=np.float64, out=cs[:, 1:])
    out = np.full(X.shape, np.nan, dtype=np.float64)
    out[:, window - 1:] = cs[:, window:] - cs[:, : n_days - window + 1]
    return out


def trailing_mean(X: np.ndarray, window: int) -> np.ndarray:
    """Moyenne des `window` derniers jours, jour courant inclus."""
    return (_window_sums(X, window) / window).astype(np.float32)


def trailing_std(X: np.ndarray, window: int) -> np.ndarray:
    s = _window_sums(X, window)
    s2 = _window_sums(X.astype(np.float64) ** 2, window)
    mean = s / window
    var = np.clip(s2 / window - mean**2, 0, None)
    return np.sqrt(var).astype(np.float32)


def build_sales_features(V: np.ndarray, gap: int) -> dict[str, np.ndarray]:
    """Features de ventes ; chacune ne dépend que des jours <= j - gap."""
    V = V.astype(np.float32)
    zeros = (V == 0).astype(np.float32)
    feats = {
        f"lag_{gap}": shift(V, gap),
        f"lag_{gap + 7}": shift(V, gap + 7),
        f"lag_{gap + 14}": shift(V, gap + 14),
        "lag_364": shift(V, max(364, gap)),
    }
    for w in (7, 28, 56):
        feats[f"moy_{w}j"] = shift(trailing_mean(V, w), gap)
    # même jour de la semaine sur 4 semaines : lags multiples de 7, tous >= gap
    first = int(np.ceil(gap / 7) * 7)
    feats["moy_meme_jour_4sem"] = np.mean([shift(V, first + 7 * k) for k in range(4)], axis=0)
    feats["ecart_type_28j"] = shift(trailing_std(V, 28), gap)
    feats["part_zeros_56j"] = shift(trailing_mean(zeros, 56), gap)
    return feats


def group_mean_feature(V: np.ndarray, groups: np.ndarray, window: int, gap: int) -> np.ndarray:
    """Moyenne mobile du groupe (ex. magasin x rayon), ramenée à une série, décalée de gap.

    Donne au modèle un signal moins bruité que la série produit seule.
    """
    codes, inv = np.unique(groups, return_inverse=True)
    sums = np.zeros((len(codes), V.shape[1]), dtype=np.float64)
    np.add.at(sums, inv, V.astype(np.float64))
    sizes = np.bincount(inv, minlength=len(codes))[:, None]
    g = shift(trailing_mean(sums / sizes, window), gap)
    return g[inv]


def build_price_features(P: np.ndarray) -> dict[str, np.ndarray]:
    """Features de prix. Les prix M5 sont connus à l'avance (prix planifiés),
    ils peuvent donc être utilisés le jour même sans fuite."""
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_price = np.nanmean(np.where(np.isnan(P), np.nan, P), axis=1, keepdims=True)
        prev_week = shift(P, 7)
        return {
            "prix": P.astype(np.float32),
            "prix_relatif": (P / mean_price).astype(np.float32),
            "variation_prix_7j": (P / prev_week).astype(np.float32),
        }


def first_sale_day(P: np.ndarray) -> np.ndarray:
    """Premier jour où un prix existe (= produit en rayon), n_days sinon."""
    n_days = P.shape[1]
    return np.where(np.isnan(P), n_days, np.arange(n_days)[None, :]).min(axis=1)
