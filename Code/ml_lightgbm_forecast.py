"""Modele global LightGBM pour M5, au niveau produit x magasin (30 490 series).

Contrairement a MSTL/AutoETS (un modele par serie), on entraine UN SEUL modelesur TOUTES les series à la fois : il apprend les regularites communes
(saisonnalite, effet prix/SNAP/evenement, cycle de vie produit) et s'applique aussi bien aux series recentes/peu vendues qu'aux grosses series.
Split de validation = celui de la competition M5 officielle :
    - train : jusqu'a d_1913 (les 400 derniers jours servent de fenetre d'entrainement effective, le reste de l'historique sert uniquement à calculer les features de lag/rolling)
    - validation finale : d_1914 a d_1941 (28 jours), disponible uniquement dans sales_train_evaluation.csv (absent de sales_train_validation.csv)
    - un fold interne (28 jours avant la fin du train) sert a l'early stopping de LightGBM, pour ne jamais regarder la vraie validation
      pendant l'entrainement.

Objectif tweedie (adapte a une cible fortement zero-inflatee/lumpy, cf. eda_m5.py et GUIDE_ALGORITHMES_SERIES_TEMPORELLES.md).
"""

import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "Data", "M5 Forecast")
OUT_DIR = os.path.join(BASE_DIR, "eda_output")
os.makedirs(OUT_DIR, exist_ok=True)

BLUE, RED, MUTED, BASELINE_C = "#2a78d6", "#e34948", "#898781", "#c3c2b7"

TRAIN_WINDOW_DAYS = 400   # fenetre d'entrainement effective (lignes), avant les 28 j de validation
INTERNAL_EVAL_DAYS = 28   # derniers jours du train utilises pour l'early stopping
HOLDOUT_DAYS = 28         # d_1914 a d_1941, vraie validation M5


def wape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true).sum()
    return np.nan if denom == 0 else np.abs(y_true - y_pred).sum() / denom


# ---------------------------------------------------------------------------
# 1. Chargement + construction des matrices larges (series x jours)
# ---------------------------------------------------------------------------
def load_arrays():
    print("Chargement des donnees...")
    calendar = pd.read_csv(os.path.join(DATA_DIR, "calendar.csv"), parse_dates=["date"])
    sales = pd.read_csv(
        os.path.join(DATA_DIR, "sales_train_evaluation.csv"),
        dtype={"id": "category", "item_id": "category", "dept_id": "category",
               "cat_id": "category", "store_id": "category", "state_id": "category"},
    )
    prices = pd.read_csv(
        os.path.join(DATA_DIR, "sell_prices.csv"),
        dtype={"store_id": "category", "item_id": "category", "wm_yr_wk": "int32", "sell_price": "float32"},
    )

    d_cols = [c for c in sales.columns if c.startswith("d_")]
    n_days = len(d_cols)
    n_series = len(sales)
    V = sales[d_cols].to_numpy(dtype=np.int16)  # (n_series, n_days)
    print(f"  matrice ventes : {V.shape} ({V.nbytes/1e6:.0f} Mo)")

    meta = sales[["item_id", "store_id", "dept_id", "cat_id", "state_id"]].reset_index(drop=True)

    cal = calendar.set_index("d").loc[d_cols].reset_index()
    weekday = cal["wday"].to_numpy(np.int8)          # 1..7
    month = cal["month"].to_numpy(np.int8)
    year = cal["year"].to_numpy(np.int16)
    wm_yr_wk = cal["wm_yr_wk"].to_numpy(np.int32)
    event1 = cal["event_type_1"].fillna("None").to_numpy()
    snap = {s: cal[f"snap_{s}"].to_numpy(np.int8) for s in ["CA", "TX", "WI"]}
    snap_by_row = np.stack([snap[s] for s in meta["state_id"]], axis=0)  # (n_series, n_days) via state per row
    dates = cal["date"].to_numpy()

    # --- prix : pivot (store_id_item_id) x wm_yr_wk, puis expansion vers les jours
    prices = prices.copy()
    prices["sid"] = prices["store_id"].astype(str) + "_" + prices["item_id"].astype(str)
    price_pivot = prices.pivot(index="sid", columns="wm_yr_wk", values="sell_price")
    row_sid = (meta["store_id"].astype(str) + "_" + meta["item_id"].astype(str)).to_numpy()
    price_pivot = price_pivot.reindex(row_sid)

    week_cols = price_pivot.columns.to_numpy()
    week_pos = {w: i for i, w in enumerate(week_cols)}
    day_to_col = np.array([week_pos.get(w, -1) for w in wm_yr_wk])
    price_vals = price_pivot.to_numpy(dtype=np.float32)  # (n_series, n_weeks)
    valid_day = day_to_col >= 0
    P = np.full((n_series, n_days), np.nan, dtype=np.float32)
    P[:, valid_day] = price_vals[:, day_to_col[valid_day]]
    print(f"  matrice prix    : {P.shape}, {np.isnan(P).mean()*100:.1f}% de jours sans prix (produit pas encore en vente)")

    return dict(V=V, P=P, meta=meta, weekday=weekday, month=month, year=year,
                event1=event1, snap_by_row=snap_by_row, dates=dates, d_cols=d_cols)


# ---------------------------------------------------------------------------
# 2. Features vectorisees (numpy, alignees sur l'axe "jour")
# ---------------------------------------------------------------------------
def rolling_mean_prior(V, window):
    """Moyenne mobile des `window` jours PRECEDENT le jour courant (pas de fuite)."""
    n_series, n_days = V.shape
    cs = np.zeros((n_series, n_days + 1), dtype=np.float64)
    np.cumsum(V, axis=1, dtype=np.float64, out=cs[:, 1:])
    out = np.full((n_series, n_days), np.nan, dtype=np.float32)
    for j in range(window, n_days):
        out[:, j] = (cs[:, j] - cs[:, j - window]) / window
    return out


def rolling_std_prior(V, window):
    n_series, n_days = V.shape
    cs = np.zeros((n_series, n_days + 1), dtype=np.float64)
    cs2 = np.zeros((n_series, n_days + 1), dtype=np.float64)
    np.cumsum(V, axis=1, dtype=np.float64, out=cs[:, 1:])
    np.cumsum(V.astype(np.float64) ** 2, axis=1, out=cs2[:, 1:])
    out = np.full((n_series, n_days), np.nan, dtype=np.float32)
    for j in range(window, n_days):
        s = cs[:, j] - cs[:, j - window]
        s2 = cs2[:, j] - cs2[:, j - window]
        mean = s / window
        var = np.clip(s2 / window - mean ** 2, 0, None)
        out[:, j] = np.sqrt(var)
    return out


def lag(V, k):
    n_series, n_days = V.shape
    out = np.full((n_series, n_days), np.nan, dtype=np.float32)
    out[:, k:] = V[:, :-k]
    return out


def build_features(data):
    print("Calcul des features (lags, rolling, prix)...")
    V, P = data["V"], data["P"]
    feats = {}
    feats["lag_7"] = lag(V, 7)
    feats["lag_28"] = lag(V, 28)
    feats["roll_mean_7"] = rolling_mean_prior(V, 7)
    feats["roll_mean_28"] = rolling_mean_prior(V, 28)
    feats["roll_std_28"] = rolling_std_prior(V, 28)
    feats["price"] = P
    # prix relatif a sa propre moyenne mobile 28j -> proxy de promo/remise
    roll_price_28 = rolling_mean_prior(np.nan_to_num(P, nan=0.0), 28)
    with np.errstate(invalid="ignore", divide="ignore"):
        feats["price_ratio_28"] = P / np.where(roll_price_28 == 0, np.nan, roll_price_28)
    # anciennete depuis le 1er jour ou un prix existe (= produit en rayon)
    n_days = V.shape[1]
    first_priced = np.where(np.isnan(P), n_days, np.arange(n_days)).min(axis=1)
    day_idx = np.arange(n_days)
    feats["days_since_release"] = day_idx[None, :] - first_priced[:, None]
    return feats, first_priced


# ---------------------------------------------------------------------------
# 3. Aplatissement en tableau long pour un ensemble de jours donne
# ---------------------------------------------------------------------------
def flatten_days(data, feats, first_priced, day_indices, sample_frac=1.0, seed=0):
    V, meta = data["V"], data["meta"]
    n_series = V.shape[0]
    rows = []
    rng = np.random.default_rng(seed)

    for j in day_indices:
        released = first_priced <= j
        idx = np.where(released)[0]
        if sample_frac < 1.0:
            idx = rng.choice(idx, size=int(len(idx) * sample_frac), replace=False)
        if len(idx) == 0:
            continue
        chunk = pd.DataFrame({
            "item_id": meta["item_id"].to_numpy()[idx],
            "store_id": meta["store_id"].to_numpy()[idx],
            "dept_id": meta["dept_id"].to_numpy()[idx],
            "cat_id": meta["cat_id"].to_numpy()[idx],
            "state_id": meta["state_id"].to_numpy()[idx],
            "weekday": data["weekday"][j],
            "month": data["month"][j],
            "event_type_1": data["event1"][j],
            "snap": data["snap_by_row"][idx, j],
            "lag_7": feats["lag_7"][idx, j],
            "lag_28": feats["lag_28"][idx, j],
            "roll_mean_7": feats["roll_mean_7"][idx, j],
            "roll_mean_28": feats["roll_mean_28"][idx, j],
            "roll_std_28": feats["roll_std_28"][idx, j],
            "price": feats["price"][idx, j],
            "price_ratio_28": feats["price_ratio_28"][idx, j],
            "days_since_release": feats["days_since_release"][idx, j],
            "d_idx": j,
            "y": V[idx, j],
        })
        rows.append(chunk)

    df = pd.concat(rows, ignore_index=True)
    for c in ["item_id", "store_id", "dept_id", "cat_id", "state_id", "weekday", "month", "event_type_1"]:
        df[c] = df[c].astype("category")
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    data = load_arrays()
    n_days = data["V"].shape[1]
    feats, first_priced = build_features(data)

    holdout_days = np.arange(n_days - HOLDOUT_DAYS, n_days)
    train_end = n_days - HOLDOUT_DAYS
    train_start = max(28, train_end - TRAIN_WINDOW_DAYS)
    internal_eval_days = np.arange(train_end - INTERNAL_EVAL_DAYS, train_end)
    train_days = np.arange(train_start, train_end - INTERNAL_EVAL_DAYS)

    print(f"train : jours {train_days[0]}-{train_days[-1]} ({len(train_days)} j) | "
          f"eval interne : {internal_eval_days[0]}-{internal_eval_days[-1]} | "
          f"holdout M5 (d_1914-1941) : {holdout_days[0]}-{holdout_days[-1]}\n")

    print("Construction du tableau d'entrainement...")
    df_train = flatten_days(data, feats, first_priced, train_days)
    df_eval = flatten_days(data, feats, first_priced, internal_eval_days)
    df_hold = flatten_days(data, feats, first_priced, holdout_days)
    print(f"  train={len(df_train):,} lignes, eval_interne={len(df_eval):,}, holdout={len(df_hold):,}\n")

    feature_cols = ["item_id", "store_id", "dept_id", "cat_id", "state_id", "weekday", "month",
                     "event_type_1", "snap", "lag_7", "lag_28", "roll_mean_7", "roll_mean_28",
                     "roll_std_28", "price", "price_ratio_28", "days_since_release"]
    cat_cols = ["item_id", "store_id", "dept_id", "cat_id", "state_id", "weekday", "month", "event_type_1"]

    # aligner les categories entre train/eval/holdout
    for c in cat_cols:
        cats = pd.api.types.union_categoricals(
            [df_train[c], df_eval[c], df_hold[c]]
        ).categories
        df_train[c] = df_train[c].cat.set_categories(cats)
        df_eval[c] = df_eval[c].cat.set_categories(cats)
        df_hold[c] = df_hold[c].cat.set_categories(cats)

    print("Entrainement LightGBM (objectif tweedie)...")
    train_set = lgb.Dataset(df_train[feature_cols], label=df_train["y"], categorical_feature=cat_cols)
    eval_set = lgb.Dataset(df_eval[feature_cols], label=df_eval["y"], categorical_feature=cat_cols, reference=train_set)

    params = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.1,
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 128,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "verbose": -1,
    }
    model = lgb.train(
        params, train_set, num_boost_round=2000, valid_sets=[eval_set],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)],
    )

    print(f"\nMeilleure iteration : {model.best_iteration}\n")

    # --- evaluation sur le vrai holdout M5 (d_1914-1941) ---
    pred = model.predict(df_hold[feature_cols], num_iteration=model.best_iteration)
    pred = np.clip(pred, 0, None)
    df_hold = df_hold.assign(pred_lgb=pred)

    wape_baseline = wape(df_hold["y"], df_hold["lag_7"])
    wape_lgb = wape(df_hold["y"], df_hold["pred_lgb"])
    print(f"=== Holdout M5 officiel (d_1914-1941, {HOLDOUT_DAYS} jours, {df_hold['store_id'].nunique()} magasins, "
          f"{df_hold['item_id'].nunique()} produits) ===")
    print(f"WAPE baseline (SeasonalNaive-7 = lag_7) : {wape_baseline:.1%}")
    print(f"WAPE LightGBM (modele global)            : {wape_lgb:.1%}")
    if wape_lgb < wape_baseline:
        print(f"-> LightGBM bat la baseline de {(1 - wape_lgb / wape_baseline):.0%}\n")
    else:
        print("-> ATTENTION : LightGBM ne bat pas la baseline sur ce holdout\n")

    print("WAPE par categorie :")
    for cat, g in df_hold.groupby("cat_id", observed=True):
        print(f"  {cat:<10} baseline={wape(g['y'], g['lag_7']):.1%}  lightgbm={wape(g['y'], g['pred_lgb']):.1%}  "
              f"(n={len(g):,})")

    df_hold.to_csv(os.path.join(OUT_DIR, "lgb_holdout_predictions.csv"), index=False)

    # --- figures ---
    fi = pd.DataFrame({"feature": feature_cols, "importance": model.feature_importance(importance_type="gain")})
    fi = fi.sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(fi["feature"], fi["importance"], color=BLUE)
    ax.set_title("Importance des features (gain LightGBM)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "lgb_feature_importance.png"), bbox_inches="tight")
    plt.close(fig)

    daily = df_hold.groupby("d_idx").agg(y=("y", "sum"), pred=("pred_lgb", "sum"), baseline=("lag_7", "sum"))
    daily.index = data["dates"][daily.index]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(daily.index, daily["y"], color="#0b0b0b", linewidth=1.4, label="reel")
    ax.plot(daily.index, daily["baseline"], color=MUTED, linewidth=1.2, linestyle=":", label="baseline (lag_7)")
    ax.plot(daily.index, daily["pred"], color=RED, linewidth=1.4, linestyle="--", label="LightGBM")
    ax.set_title(f"Holdout M5 (d_1914-1941) : ventes totales, toutes series ({len(df_hold['store_id'].unique())} magasins)")
    ax.set_ylabel("unites vendues")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "lgb_holdout_total.png"), bbox_inches="tight")
    plt.close(fig)

    print(f"\nFigures : eda_output/lgb_feature_importance.png, eda_output/lgb_holdout_total.png")
    print(f"Predictions detaillees : eda_output/lgb_holdout_predictions.csv")


if __name__ == "__main__":
    main()
