"""Modèle global LightGBM, prévision directe à 28 jours au niveau produit x magasin.

Un seul modèle est entraîné sur toutes les séries à la fois : il apprend les
régularités communes (saisonnalité, prix, SNAP, événements, cycle de vie des
produits) et s'applique aussi aux séries courtes ou peu vendues.

Découpage temporel (identique au holdout officiel M5 quand on utilise les
vraies données : d_1914 à d_1941) :

    [ ... historique pour les features ... | train (train_days) | éval (28 j) | holdout (28 j) ]

- train : jours utilisés pour l'apprentissage ;
- éval : 28 jours juste avant le holdout, pour l'early stopping uniquement ;
- holdout : jamais vu pendant l'apprentissage ni le réglage.

Toutes les features de ventes sont décalées de `gap` = 28 jours (voir
features.py) : la prévision des 28 jours du holdout est faite en une fois,
depuis la dernière date connue.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import STATES, M5Data
from .features import build_price_features, build_sales_features, first_sale_day, group_mean_feature
from .metrics import bias, paired_bootstrap_wape, rmse, wape


@dataclass
class GlobalModelConfig:
    horizon: int = 28
    gap: int = 28
    train_days: int = 364
    eval_days: int = 28
    learning_rate: float = 0.05
    num_leaves: int = 127
    min_data_in_leaf: int = 100
    max_rounds: int = 2000
    early_stopping: int = 50
    seed: int = 0
    n_boot: int = 1000


SERIES_CATS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
DAY_CATS = ["jour_semaine", "mois", "evenement"]


@dataclass
class Prepared:
    V: np.ndarray                 # (n_series, n_days) ventes
    feats: dict[str, np.ndarray]  # features (n_series, n_days)
    series_codes: dict[str, np.ndarray]
    day_feats: dict[str, np.ndarray]
    snap: np.ndarray              # (n_series, n_days)
    first_day: np.ndarray         # premier jour en rayon (index dans la fenêtre)
    dates: np.ndarray
    meta: pd.DataFrame
    offset: int                   # index du premier jour de la fenêtre dans M5


def price_matrix(data: M5Data) -> np.ndarray:
    """Prix journalier (n_series, n_days), NaN avant la mise en rayon."""
    sales, cal = data.sales, data.calendar.set_index("d").loc[data.d_cols]
    prices = data.prices
    sid = prices["store_id"].astype(str) + "|" + prices["item_id"].astype(str)
    pivot = prices.assign(sid=sid).pivot(index="sid", columns="wm_yr_wk", values="sell_price")
    row_sid = sales["store_id"].astype(str) + "|" + sales["item_id"].astype(str)
    pivot = pivot.reindex(row_sid.to_numpy())
    week_pos = {w: i for i, w in enumerate(pivot.columns)}
    day_col = np.array([week_pos.get(w, -1) for w in cal["wm_yr_wk"]])
    vals = pivot.to_numpy(dtype=np.float32)
    P = np.full((len(sales), len(day_col)), np.nan, dtype=np.float32)
    ok = day_col >= 0
    P[:, ok] = vals[:, day_col[ok]]
    return P


def prepare(data: M5Data, cfg: GlobalModelConfig) -> Prepared:
    d_cols = data.d_cols
    n_days = len(d_cols)
    lookback = max(364, cfg.gap + 14, cfg.gap + 55) + 1
    need = cfg.train_days + cfg.eval_days + cfg.horizon + lookback
    offset = max(0, n_days - need)

    V = data.sales[d_cols].to_numpy(dtype=np.int16)
    P = price_matrix(data)
    first_day = first_sale_day(P) - offset
    V, P = V[:, offset:], P[:, offset:]

    feats = build_sales_features(V, cfg.gap)
    meta = data.sales[SERIES_CATS].reset_index(drop=True)
    store_dept = (meta["store_id"].astype(str) + "|" + meta["dept_id"].astype(str)).to_numpy()
    feats["moy_28j_magasin_rayon"] = group_mean_feature(V, store_dept, 28, cfg.gap)
    feats["moy_28j_produit_tous_magasins"] = group_mean_feature(V, meta["item_id"].astype(str).to_numpy(), 28, cfg.gap)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        feats.update(build_price_features(P))
    feats["anciennete_j"] = (np.arange(V.shape[1])[None, :] - first_day[:, None]).astype(np.float32)

    series_codes = {c: meta[c].astype("category").cat.codes.to_numpy(np.int32) + 1 for c in SERIES_CATS}

    cal = data.calendar.set_index("d").loc[d_cols].iloc[offset:]
    day_feats = {
        "jour_semaine": cal["wday"].to_numpy(np.int32),
        "mois": cal["month"].to_numpy(np.int32),
        "jour_du_mois": pd.to_datetime(cal["date"]).dt.day.to_numpy(np.int32),
        "evenement": cal["event_type_1"].astype("category").cat.codes.to_numpy(np.int32) + 1,  # 0 = aucun
    }
    state_idx = meta["state_id"].astype(str).map({s: i for i, s in enumerate(STATES)}).to_numpy()
    snap_by_state = np.stack([cal[f"snap_{s}"].to_numpy(np.int8) for s in STATES])
    snap = snap_by_state[state_idx]
    return Prepared(V=V, feats=feats, series_codes=series_codes, day_feats=day_feats, snap=snap,
                    first_day=first_day, dates=pd.to_datetime(cal["date"]).to_numpy(), meta=meta,
                    offset=offset)


def feature_names(prep: Prepared) -> list[str]:
    return SERIES_CATS + list(prep.day_feats) + ["snap"] + list(prep.feats)


def design_matrix(prep: Prepared, days: np.ndarray, only_released: bool = True):
    """Tableau (lignes = série x jour, ordre série puis jour) pour les jours donnés."""
    n_series = prep.V.shape[0]
    mask = np.ones((n_series, len(days)), dtype=bool)
    if only_released:
        mask = prep.first_day[:, None] <= days[None, :]
    n_feat = len(SERIES_CATS) + len(prep.day_feats) + 1 + len(prep.feats)
    X = np.empty((int(mask.sum()), n_feat), dtype=np.float32)  # pré-alloué : économise la RAM
    k = 0
    for c in SERIES_CATS:
        X[:, k] = np.broadcast_to(prep.series_codes[c][:, None], mask.shape)[mask]
        k += 1
    for v in prep.day_feats.values():
        X[:, k] = np.broadcast_to(v[days][None, :], mask.shape)[mask]
        k += 1
    X[:, k] = prep.snap[:, days][mask]
    k += 1
    for v in prep.feats.values():
        X[:, k] = v[:, days][mask]
        k += 1
    y = prep.V[:, days][mask].astype(np.float32)
    return X, y, mask


def baselines(V: np.ndarray, last_day: int, horizon: int) -> dict[str, np.ndarray]:
    """Baselines calculées uniquement avec les jours <= last_day."""
    week = V[:, last_day - 6: last_day + 1].astype(float)
    reps = int(np.ceil(horizon / 7))
    return {
        "SeasonalNaive_7": np.tile(week, reps)[:, :horizon],
        "Moyenne_28j": np.repeat(V[:, last_day - 27: last_day + 1].mean(axis=1, keepdims=True), horizon, axis=1),
    }


def run_global_model(data: M5Data, cfg: GlobalModelConfig, out_dir: str | Path, verbose: bool = True) -> dict:
    import lightgbm as lgb

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = print if verbose else (lambda *a, **k: None)

    prep = prepare(data, cfg)
    n_days = prep.V.shape[1]
    hold_days = np.arange(n_days - cfg.horizon, n_days)
    eval_days = np.arange(hold_days[0] - cfg.eval_days, hold_days[0])
    train_days = np.arange(eval_days[0] - cfg.train_days, eval_days[0])
    if train_days[0] < 0:
        raise ValueError("Historique trop court pour la configuration demandée.")

    names = feature_names(prep)
    cat_feats = SERIES_CATS + DAY_CATS
    X_tr, y_tr, _ = design_matrix(prep, train_days)
    X_ev, y_ev, _ = design_matrix(prep, eval_days)
    X_ho, y_ho, _ = design_matrix(prep, hold_days, only_released=False)
    log(f"train={len(y_tr):,} lignes | eval={len(y_ev):,} | holdout={len(y_ho):,} "
        f"({prep.V.shape[0]:,} séries x {cfg.horizon} j)")

    params = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.1,
        "metric": "tweedie",  # early stopping sur la déviance (la L1 pousse vers 0 sur les séries intermittentes)
        "learning_rate": cfg.learning_rate,
        "num_leaves": cfg.num_leaves,
        "min_data_in_leaf": cfg.min_data_in_leaf,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "seed": cfg.seed,
        "deterministic": True,
        "verbose": -1,
    }
    dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=names, categorical_feature=cat_feats, free_raw_data=True)
    deval = lgb.Dataset(X_ev, label=y_ev, reference=dtrain)
    model = lgb.train(
        params, dtrain, num_boost_round=cfg.max_rounds, valid_sets=[deval],
        callbacks=[lgb.early_stopping(cfg.early_stopping, verbose=False), lgb.log_evaluation(200 if verbose else 0)],
    )
    n_train = int(len(y_tr))
    del X_tr, y_tr, dtrain

    n_series = prep.V.shape[0]
    pred = np.clip(model.predict(X_ho, num_iteration=model.best_iteration), 0, None).reshape(n_series, cfg.horizon)
    pred[prep.first_day[:, None] > hold_days[None, :]] = 0.0
    y_true = prep.V[:, hold_days].astype(float)
    preds = {"LightGBM": pred, **baselines(prep.V, hold_days[0] - 1, cfg.horizon)}

    meta = prep.meta
    res = {
        "config": asdict(cfg),
        "periode_holdout": [str(pd.Timestamp(prep.dates[hold_days[0]]).date()),
                            str(pd.Timestamp(prep.dates[hold_days[-1]]).date())],
        "n_series": int(n_series),
        "n_lignes_train": n_train,
        "meilleure_iteration": int(model.best_iteration),
        "wape": {k: wape(y_true, p) for k, p in preds.items()},
        "biais": {k: bias(y_true, p) for k, p in preds.items()},
        "rmse": {k: rmse(y_true, p) for k, p in preds.items()},
        # niveau magasin x jour (somme des produits) : ce qu'un responsable de magasin regarde
        "wape_magasin_jour": {},
        "wape_par_categorie": {},
        "wape_par_magasin": {},
        "gain_vs_baselines": {},
    }
    stores = meta["store_id"].astype(str).to_numpy()
    for k, p in preds.items():
        agg_t = pd.DataFrame(y_true).groupby(stores).sum().to_numpy()
        agg_p = pd.DataFrame(p).groupby(stores).sum().to_numpy()
        res["wape_magasin_jour"][k] = wape(agg_t, agg_p)
    for col, key in (("cat_id", "wape_par_categorie"), ("store_id", "wape_par_magasin")):
        groups = meta[col].astype(str).to_numpy()
        for g in sorted(set(groups)):
            m = groups == g
            res[key][g] = {k: wape(y_true[m], p[m]) for k, p in preds.items()}
    for b in ("SeasonalNaive_7", "Moyenne_28j"):
        res["gain_vs_baselines"][b] = paired_bootstrap_wape(y_true, pred, preds[b], n_boot=cfg.n_boot, seed=cfg.seed)

    imp = pd.Series(model.feature_importance(importance_type="gain"), index=names).sort_values(ascending=False)
    res["importance_features"] = {k: float(v) for k, v in (imp / imp.sum()).round(4).items()}

    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    _plots(prep, hold_days, y_true, preds, imp, out_dir)

    log(f"\nHoldout {res['periode_holdout'][0]} -> {res['periode_holdout'][1]} "
        f"(meilleure itération : {res['meilleure_iteration']})")
    for k in preds:
        log(f"  WAPE {k:<16} produit x magasin x jour = {res['wape'][k]:.1%} | "
            f"magasin x jour = {res['wape_magasin_jour'][k]:.1%} | biais = {res['biais'][k]:+.1%} | "
            f"RMSE = {res['rmse'][k]:.3f}")
    for b, g in res["gain_vs_baselines"].items():
        log(f"  Gain LightGBM vs {b} : {g['gain']:.1%} (IC 95 % : {g['ic95_bas']:.1%} ; {g['ic95_haut']:.1%})")
    return res


def _plots(prep, hold_days, y_true, preds, imp, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .plotting import BLUE, INK, MUTED, RED, apply_style

    apply_style()
    dates = prep.dates[hold_days]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(dates, y_true.sum(axis=0), color=INK, lw=2, label="Réel")
    ax.plot(dates, preds["SeasonalNaive_7"].sum(axis=0), color=MUTED, lw=2, ls=":", label="SeasonalNaive 7")
    ax.plot(dates, preds["Moyenne_28j"].sum(axis=0), color=BLUE, lw=2, ls="-.", label="Moyenne 28 j")
    ax.plot(dates, preds["LightGBM"].sum(axis=0), color=RED, lw=2, ls="--", label="LightGBM")
    ax.set_title("Holdout 28 jours : ventes totales, toutes séries", pad=28)
    ax.set_ylabel("unités vendues")
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    import matplotlib.dates as mdates

    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%Y"))
    ax.grid(axis="x", visible=False)
    fig.savefig(out_dir / "holdout_total.png", bbox_inches="tight")
    plt.close(fig)

    top = (imp / imp.sum()).head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values * 100, color=BLUE, height=0.6)
    ax.set_xlabel("part du gain total (%)")
    ax.set_title("Importance des features (gain LightGBM, top 15)")
    fig.savefig(out_dir / "importance_features.png", bbox_inches="tight")
    plt.close(fig)
