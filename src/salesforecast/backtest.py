"""Backtest annuel par magasin : MSTL(7, 365) + AutoETS contre deux baselines.

Baselines :
    - SeasonalNaive(7)   : répète la dernière semaine connue (fin décembre) ;
    - SeasonalNaive(364) : même jour de la semaine, un an plus tôt. C'est la
      baseline exigeante pour un horizon d'un an : elle capte déjà la saisonnalité
      annuelle et les fêtes.

Pour chaque année cible Y, on entraîne sur tout l'historique jusqu'au
31 décembre de Y-1, puis on prévoit l'année Y entière en une fois (horizon
365 jours, ou la partie disponible pour la dernière année). C'est une
validation par origine glissante (« rolling origin ») : jamais de mélange
aléatoire des dates, donc pas de fuite du futur vers le passé.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import bias, wape

MODEL_COL = "MSTL"
BASELINE_COL = "SeasonalNaive"          # saison 7
BASELINE_364_COL = "SeasonalNaive_364"


def forecast_year(long_df: pd.DataFrame, year: int) -> pd.DataFrame | None:
    """Prévision de l'année `year` pour toutes les séries ; None si pas de réel."""
    from statsforecast import StatsForecast
    from statsforecast.models import MSTL, AutoETS, SeasonalNaive

    cutoff = pd.Timestamp(f"{year - 1}-12-31")
    train = long_df[long_df["ds"] <= cutoff]
    test = long_df[(long_df["ds"] > cutoff) & (long_df["ds"] <= pd.Timestamp(f"{year}-12-31"))]
    if test.empty or train["ds"].nunique() < 2 * 365:
        return None
    sf = StatsForecast(
        models=[
            SeasonalNaive(season_length=7),
            SeasonalNaive(season_length=364, alias=BASELINE_364_COL),
            MSTL(season_length=[7, 365], trend_forecaster=AutoETS(season_length=1, model="ZZN")),
        ],
        freq="D",
    )
    fc = sf.forecast(df=train[["unique_id", "ds", "y"]], h=test["ds"].nunique())
    return test.merge(fc, on=["unique_id", "ds"], how="left")


def summarize(merged: pd.DataFrame, year: int, partial: bool) -> pd.DataFrame:
    rows = []
    for store, g in merged.groupby("unique_id"):
        rows.append({
            "annee": year,
            "magasin": store,
            "n_jours": int(g["y"].notna().sum()),
            "annee_partielle": partial,
            "wape_baseline": wape(g["y"], g[BASELINE_COL]),
            "wape_baseline_364": wape(g["y"], g[BASELINE_364_COL]),
            "wape_mstl": wape(g["y"], g[MODEL_COL]),
            "biais_mstl": bias(g["y"], g[MODEL_COL]),
        })
    return pd.DataFrame(rows)


def run_store_backtest(long_df: pd.DataFrame, years: list[int], out_dir: str | Path,
                       verbose: bool = True) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = print if verbose else (lambda *a, **k: None)
    last = long_df["ds"].max()

    summaries, folds = [], {}
    for year in years:
        merged = forecast_year(long_df, year)
        if merged is None:
            log(f"{year} : pas assez de données, ignoré")
            continue
        partial = pd.Timestamp(f"{year}-12-31") > last
        s = summarize(merged, year, partial)
        summaries.append(s)
        folds[year] = merged
        wins = int((s["wape_mstl"] < s["wape_baseline"]).sum())
        wins364 = int((s["wape_mstl"] < s["wape_baseline_364"]).sum())
        log(f"{year}{' (partielle)' if partial else ''} : WAPE moyen SN7 = {s['wape_baseline'].mean():.1%}"
            f" | SN364 = {s['wape_baseline_364'].mean():.1%} | MSTL = {s['wape_mstl'].mean():.1%}"
            f" | MSTL gagne sur {wins}/{len(s)} (vs SN7), {wins364}/{len(s)} (vs SN364)")

    if not summaries:
        raise ValueError("Aucune année exploitable pour le backtest.")
    table = pd.concat(summaries, ignore_index=True)
    table.to_csv(out_dir / "backtest_magasins.csv", index=False, float_format="%.4f")

    per_year = {}
    for year, s in table.groupby("annee"):
        per_year[str(year)] = {
            "annee_partielle": bool(s["annee_partielle"].iloc[0]),
            "n_jours": int(s["n_jours"].iloc[0]),
            "wape_moyen_baseline": float(s["wape_baseline"].mean()),
            "wape_moyen_baseline_364": float(s["wape_baseline_364"].mean()),
            "wape_moyen_mstl": float(s["wape_mstl"].mean()),
            "magasins_gagnes_vs_baseline_364": int((s["wape_mstl"] < s["wape_baseline_364"]).sum()),
            "biais_moyen_mstl": float(s["biais_mstl"].mean()),
            "magasins_gagnes_par_mstl": int((s["wape_mstl"] < s["wape_baseline"]).sum()),
            "n_magasins": int(len(s)),
        }
    res = {
        "derniere_date": str(last.date()),
        "par_annee": per_year,
        "global": {
            "wape_moyen_baseline": float(table["wape_baseline"].mean()),
            "wape_moyen_baseline_364": float(table["wape_baseline_364"].mean()),
            "wape_moyen_mstl": float(table["wape_mstl"].mean()),
            "folds_gagnes_vs_baseline_364": int((table["wape_mstl"] < table["wape_baseline_364"]).sum()),
            "folds_gagnes_par_mstl": int((table["wape_mstl"] < table["wape_baseline"]).sum()),
            "n_folds": int(len(table)),
        },
    }
    (out_dir / "backtest_magasins.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    _plots(long_df, table, folds, out_dir)
    return res


def _plots(long_df, table, folds, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .plotting import BASELINE, INK, MUTED, RED, apply_style

    apply_style()
    years = sorted(table["annee"].unique())
    fig, axes = plt.subplots(1, len(years), figsize=(4.2 * len(years), 4), sharey=True, squeeze=False)
    for ax, year in zip(axes[0], years):
        s = table[table["annee"] == year].sort_values("magasin")
        x = np.arange(len(s))
        ax.bar(x - 0.27, s["wape_baseline"] * 100, width=0.26, color=BASELINE, label="SeasonalNaive 7")
        ax.bar(x, s["wape_baseline_364"] * 100, width=0.26, color=MUTED, label="SeasonalNaive 364")
        ax.bar(x + 0.27, s["wape_mstl"] * 100, width=0.26, color=RED, label="MSTL")
        ax.set_xticks(x, s["magasin"], rotation=45, ha="right")
        suffix = " (partielle)" if s["annee_partielle"].iloc[0] else ""
        ax.set_title(f"{year}{suffix}")
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("WAPE (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Backtest annuel par magasin : WAPE, plus bas = meilleur")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.93))
    fig.savefig(out_dir / "backtest_magasins.png", bbox_inches="tight")
    plt.close(fig)

    # exemple détaillé : premier magasin, première année complète
    full = [y for y in years if not table[table["annee"] == y]["annee_partielle"].iloc[0]]
    year = full[-1] if full else years[-1]
    merged = folds[year]
    store = sorted(merged["unique_id"].unique())[0]
    act = merged[merged["unique_id"] == store]
    hist = long_df[(long_df["unique_id"] == store)
                   & (long_df["ds"] > pd.Timestamp(f"{year - 1}-06-30"))
                   & (long_df["ds"] <= pd.Timestamp(f"{year - 1}-12-31"))]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(hist["ds"], hist["y"], color=BASELINE, lw=1, label="historique")
    ax.plot(act["ds"], act["y"], color=INK, lw=1.2, label="réel")
    ax.plot(act["ds"], act[BASELINE_364_COL], color=MUTED, lw=1.2, ls=":", label="SeasonalNaive 364")
    ax.plot(act["ds"], act[MODEL_COL], color=RED, lw=1.5, ls="--", label="MSTL")
    ax.set_title(f"{store} : prévision de l'année {year} entraînée jusqu'au 31/12/{year - 1}")
    ax.set_ylabel("unités vendues / jour")
    ax.legend(frameon=False, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / f"backtest_exemple_{store}_{year}.png", bbox_inches="tight")
    plt.close(fig)
