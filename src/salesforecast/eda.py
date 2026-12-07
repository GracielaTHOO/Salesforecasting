"""Exploration complete du dataset M5 Forecasting.

Charge calendar / sales / prices, calcule les statistiques cles de la
hierarchie, de la saisonnalite, de l'intermittence de la demande et des prix,
puis sauvegarde les visualisations dans le dossier de sortie ainsi qu'un rapport
de synthese (EDA_summary.md).
"""
import os
import textwrap

import matplotlib
import numpy as np
import pandas as pd

from .data import normalize_calendar

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Fixés par run_eda() ; valeurs par défaut pour un lancement direct.
DATA_DIR = os.path.join("data", "m5")
OUT_DIR = os.path.join("results", "m5", "eda")

# ---------------------------------------------------------------------------
# Palette (fixed categorical order - see dataviz skill reference)
# ---------------------------------------------------------------------------
BLUE, AQUA, YELLOW, GREEN, VIOLET, RED, MAGENTA, ORANGE = (
    "#2a78d6", "#1baf7a", "#eda100", "#008300",
    "#4a3aa7", "#e34948", "#e87ba4", "#eb6834",
)
CAT_COLORS = [BLUE, AQUA, YELLOW, GREEN, VIOLET, RED, MAGENTA, ORANGE]
SURFACE = "#fcfcfb"
PRIMARY_INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED_INK = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": SECONDARY_INK,
    "text.color": PRIMARY_INK,
    "xtick.color": MUTED_INK,
    "ytick.color": MUTED_INK,
    "grid.color": GRIDLINE,
    "axes.grid": True,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
    "figure.dpi": 110,
})

REPORT_LINES = []


def log(msg=""):
    print(msg)
    REPORT_LINES.append(msg)


def savefig(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log(f"  -> figure sauvegardee : {name}")


# ---------------------------------------------------------------------------
# 1. Chargement des donnees
# ---------------------------------------------------------------------------
def load_data():
    log("## 1. Chargement des donnees\n")

    calendar = normalize_calendar(pd.read_csv(os.path.join(DATA_DIR, "calendar.csv"), parse_dates=["date"]))
    for c in ["weekday", "event_name_1", "event_type_1", "event_name_2", "event_type_2"]:
        calendar[c] = calendar[c].astype("category")
    for c in ["wday", "month", "year", "snap_CA", "snap_TX", "snap_WI"]:
        calendar[c] = calendar[c].astype("int16")

    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    dtype_map = {c: "category" for c in id_cols}
    sales = pd.read_csv(os.path.join(DATA_DIR, "sales_train_evaluation.csv"), dtype=dtype_map)
    d_cols = [c for c in sales.columns if c.startswith("d_")]
    sales[d_cols] = sales[d_cols].astype("int16")

    prices = pd.read_csv(
        os.path.join(DATA_DIR, "sell_prices.csv"),
        dtype={"store_id": "category", "item_id": "category", "wm_yr_wk": "int32", "sell_price": "float32"},
    )

    log(f"- calendar.csv        : {calendar.shape[0]} lignes x {calendar.shape[1]} colonnes "
        f"({calendar['date'].min().date()} -> {calendar['date'].max().date()})")
    log(f"- sales_train_evaluation.csv : {sales.shape[0]} series x {len(d_cols)} jours "
        f"(memoire ~{sales.memory_usage(deep=True).sum()/1e6:.0f} Mo)")
    log(f"- sell_prices.csv     : {prices.shape[0]:,} lignes "
        f"(memoire ~{prices.memory_usage(deep=True).sum()/1e6:.0f} Mo)")

    n_missing_sales = sales.isna().sum().sum()
    n_missing_prices = prices.isna().sum().sum()
    n_missing_cal = calendar.drop(columns=["event_name_1", "event_type_1", "event_name_2", "event_type_2"]).isna().sum().sum()
    log(f"- valeurs manquantes : sales={n_missing_sales}, prices={n_missing_prices}, "
        f"calendar (hors colonnes evenements, normalement vides)={n_missing_cal}")
    log("")
    return calendar, sales, d_cols, prices


# ---------------------------------------------------------------------------
# 2. Structure hierarchique
# ---------------------------------------------------------------------------
def explore_hierarchy(sales):
    log("## 2. Structure hierarchique\n")
    n_states = sales["state_id"].nunique()
    n_stores = sales["store_id"].nunique()
    n_cats = sales["cat_id"].nunique()
    n_depts = sales["dept_id"].nunique()
    n_items = sales["item_id"].nunique()
    log(f"- {n_states} etats, {n_stores} magasins, {n_cats} categories, {n_depts} departements, "
        f"{n_items} produits uniques, {sales.shape[0]} series (produit x magasin)")

    items_per_store = sales.groupby("store_id", observed=True)["item_id"].nunique()
    log(f"- produits par magasin : min={items_per_store.min()}, max={items_per_store.max()} "
        f"(assortiment {'identique' if items_per_store.nunique() == 1 else 'variable'} d'un magasin a l'autre)")

    dept_counts = sales.groupby(["cat_id", "dept_id"], observed=True)["item_id"].nunique().sort_index()
    log("- produits par departement :")
    for (cat, dept), n in dept_counts.items():
        log(f"    {cat:<10} {dept:<15} {n}")

    fig, ax = plt.subplots(figsize=(6, 4))
    store_state = sales[["store_id", "state_id"]].drop_duplicates().sort_values("store_id")
    state_order = sorted(sales["state_id"].unique())
    state_color = {s: CAT_COLORS[i] for i, s in enumerate(state_order)}
    counts = sales.groupby("store_id", observed=True).size().reindex(store_state["store_id"])
    colors = [state_color[s] for s in store_state["state_id"]]
    ax.bar(store_state["store_id"], counts, color=colors)
    ax.set_ylabel("nombre de series (produits)")
    ax.set_title("Nombre de series par magasin (couleur = etat)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in state_color.values()]
    ax.legend(handles, state_color.keys(), title="etat", frameon=False)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    savefig(fig, "01_hierarchy_stores.png")
    log("")


# ---------------------------------------------------------------------------
# 3. Serie agregee totale + saisonnalite
# ---------------------------------------------------------------------------
def total_series_and_seasonality(calendar, sales, d_cols):
    log("## 3. Serie temporelle agregee et saisonnalite\n")

    daily_total = sales[d_cols].sum(axis=0)
    daily_total.index = d_cols
    cal_idx = calendar.set_index("d").loc[d_cols]
    ts = pd.Series(daily_total.values, index=cal_idx["date"].values)

    log(f"- ventes totales (unites) : {ts.sum():,.0f} sur {len(ts)} jours, "
        f"moyenne/jour={ts.mean():,.0f}, ecart-type/jour={ts.std():,.0f}")

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(ts.index, ts.values, color=BLUE, linewidth=1)
    ax.plot(ts.index, ts.rolling(28).mean(), color=RED, linewidth=1.5, label="moyenne mobile 28j")
    ax.set_title("Ventes totales (toutes series) par jour")
    ax.set_ylabel("unites vendues")
    ax.legend(frameon=False)
    savefig(fig, "02_total_daily_sales.png")

    # by state / by category (small multiples via lines, <=3 series each -> ok to overlay)
    for level, name in [("state_id", "etat"), ("cat_id", "categorie")]:
        grp = sales.groupby(level, observed=True)[d_cols].sum()
        grp.columns = cal_idx["date"].values
        fig, ax = plt.subplots(figsize=(11, 4))
        for i, (k, row) in enumerate(grp.iterrows()):
            ax.plot(row.index, row.values, color=CAT_COLORS[i], linewidth=1, label=k)
        ax.set_title(f"Ventes totales par {name}")
        ax.set_ylabel("unites vendues")
        ax.legend(frameon=False, title=name)
        savefig(fig, f"03_daily_sales_by_{level}.png")

    # weekday / month seasonality
    df = pd.DataFrame({"date": ts.index, "sales": ts.values})
    df["weekday"] = df["date"].dt.day_name()
    df["month"] = df["date"].dt.month
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    wd_avg = df.groupby("weekday")["sales"].mean().reindex(weekday_order)
    month_avg = df.groupby("month")["sales"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(range(7), wd_avg.values, color=BLUE)
    axes[0].set_xticks(range(7))
    axes[0].set_xticklabels([d[:3] for d in weekday_order], rotation=0)
    axes[0].set_title("Ventes moyennes par jour de semaine")
    axes[1].bar(month_avg.index, month_avg.values, color=BLUE)
    axes[1].set_title("Ventes moyennes par mois")
    axes[1].set_xticks(range(1, 13))
    savefig(fig, "04_seasonality_weekday_month.png")

    top_wd = wd_avg.idxmax()
    log(f"- jour le plus vendeur en moyenne : {top_wd} ({wd_avg.max():,.0f} unites) vs "
        f"{wd_avg.idxmin()} ({wd_avg.min():,.0f})")
    log(f"- amplitude saisonniere mensuelle : {month_avg.max()/month_avg.min():.2f}x entre le mois le plus "
        f"fort ({month_avg.idxmax()}) et le plus faible ({month_avg.idxmin()})")
    log("")
    return ts, cal_idx


# ---------------------------------------------------------------------------
# 4. Effets calendaires : events et SNAP
# ---------------------------------------------------------------------------
def calendar_effects(calendar, ts, cal_idx):
    log("## 4. Effets evenements et SNAP\n")

    df = pd.DataFrame({"date": ts.index, "sales": ts.values}).merge(
        calendar[["date", "event_type_1", "snap_CA", "snap_TX", "snap_WI"]], on="date", how="left"
    )

    has_event = df["event_type_1"].notna()
    log(f"- vente moyenne un jour avec evenement : {df.loc[has_event, 'sales'].mean():,.0f} "
        f"vs sans evenement : {df.loc[~has_event, 'sales'].mean():,.0f}")

    ev_avg = df.groupby("event_type_1", observed=True)["sales"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(ev_avg.index.astype(str), ev_avg.values, color=BLUE)
    ax.axhline(df.loc[~has_event, "sales"].mean(), color=MUTED_INK, linestyle="--", linewidth=1,
               label="moyenne jours sans evenement")
    ax.set_title("Ventes moyennes par type d'evenement")
    ax.legend(frameon=False)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    savefig(fig, "05_event_type_effect.png")

    # SNAP effect per state
    fig, ax = plt.subplots(figsize=(6, 4))
    states = ["CA", "TX", "WI"]
    snap_means, nosnap_means = [], []
    for s in states:
        snap_means.append(df.loc[df[f"snap_{s}"] == 1, "sales"].mean())
        nosnap_means.append(df.loc[df[f"snap_{s}"] == 0, "sales"].mean())
    x = np.arange(len(states))
    width = 0.35
    ax.bar(x - width / 2, nosnap_means, width, color=BASELINE, label="jour sans SNAP")
    ax.bar(x + width / 2, snap_means, width, color=BLUE, label="jour SNAP")
    ax.set_xticks(x)
    ax.set_xticklabels(states)
    ax.set_title("Ventes totales moyennes : jours SNAP vs non-SNAP")
    ax.legend(frameon=False)
    savefig(fig, "06_snap_effect.png")

    for s, sm, nm in zip(states, snap_means, nosnap_means):
        log(f"- {s} : +{(sm/nm - 1)*100:.1f}% de ventes totales les jours SNAP vs non-SNAP")
    log("")


# ---------------------------------------------------------------------------
# 5. Intermittence de la demande (par serie produit x magasin)
# ---------------------------------------------------------------------------
def intermittency_analysis(sales, d_cols):
    log("## 5. Intermittence de la demande\n")

    values = sales[d_cols].to_numpy(dtype=np.float32)
    n_periods = values.shape[1]

    zero_frac = (values == 0).mean(axis=1)
    mean = values.mean(axis=1)
    std = values.std(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv2 = np.where(mean > 0, (std / mean) ** 2, np.nan)
        n_nonzero = (values > 0).sum(axis=1)
        adi = np.where(n_nonzero > 0, n_periods / n_nonzero, np.nan)

    log(f"- fraction moyenne de jours a zero vente par serie : {zero_frac.mean()*100:.1f}% "
        f"(mediane {np.median(zero_frac)*100:.1f}%)")

    valid = ~np.isnan(cv2) & ~np.isnan(adi)
    adi_v, cv2_v = adi[valid], cv2[valid]

    def classify(a, c):
        if a < 1.32 and c < 0.49:
            return "Smooth"
        if a >= 1.32 and c < 0.49:
            return "Intermittent"
        if a < 1.32 and c >= 0.49:
            return "Erratic"
        return "Lumpy"

    classes = np.array([classify(a, c) for a, c in zip(adi_v, cv2_v)])
    class_order = ["Smooth", "Intermittent", "Erratic", "Lumpy"]
    class_colors = {k: CAT_COLORS[i] for i, k in enumerate(class_order)}
    counts = pd.Series(classes).value_counts().reindex(class_order).fillna(0)

    # volume share per class
    total_vol = values.sum(axis=1)
    vol_by_class = pd.Series(total_vol[valid]).groupby(classes).sum()
    vol_by_class = vol_by_class.reindex(class_order).fillna(0)
    vol_share = vol_by_class / vol_by_class.sum() * 100

    log("- classification Syntetos-Boylan (ADI = intervalle moyen entre ventes, CV2 = variabilite quantite) :")
    for k in class_order:
        log(f"    {k:<13} {int(counts[k]):>6} series ({counts[k]/counts.sum()*100:5.1f}%) "
            f"-> {vol_share[k]:5.1f}% du volume total")

    fig, ax = plt.subplots(figsize=(6.5, 5))
    rng = np.random.default_rng(0)
    sample_idx = rng.choice(len(adi_v), size=min(8000, len(adi_v)), replace=False)
    for k in class_order:
        mask = classes[sample_idx] == k
        ax.scatter(adi_v[sample_idx][mask], cv2_v[sample_idx][mask], s=4, alpha=0.4,
                   color=class_colors[k], label=k)
    ax.axvline(1.32, color=MUTED_INK, linewidth=0.8, linestyle="--")
    ax.axhline(0.49, color=MUTED_INK, linewidth=0.8, linestyle="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("ADI (intervalle moyen entre 2 ventes)")
    ax.set_ylabel("CV2 (variabilite de la quantite)")
    ax.set_title("Classification de la demande par serie (echantillon)")
    ax.legend(frameon=False, markerscale=3)
    savefig(fig, "07_intermittency_classification.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(zero_frac * 100, bins=40, color=BLUE)
    ax.set_xlabel("% de jours a zero vente")
    ax.set_title("Distribution du taux de jours a zero vente (par serie)")
    savefig(fig, "08_zero_fraction_distribution.png")
    log("")
    return zero_frac, total_vol


# ---------------------------------------------------------------------------
# 6. Concentration du volume (Pareto / ABC)
# ---------------------------------------------------------------------------
def pareto_analysis(sales, total_vol):
    log("## 6. Concentration du volume (analyse Pareto)\n")

    vol_sorted = np.sort(total_vol)[::-1]
    cum_vol = np.cumsum(vol_sorted) / vol_sorted.sum() * 100
    cum_items = np.arange(1, len(vol_sorted) + 1) / len(vol_sorted) * 100

    idx20 = np.searchsorted(cum_items, 20)
    log(f"- les 20% de series les plus vendues representent {cum_vol[idx20]:.1f}% du volume total")
    idx_share80 = np.searchsorted(cum_vol, 80)
    log(f"- {cum_items[idx_share80]:.1f}% des series suffisent a couvrir 80% du volume")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(cum_items, cum_vol, color=BLUE, linewidth=1.5)
    ax.plot([0, 100], [0, 100], color=BASELINE, linewidth=1, linestyle="--")
    ax.set_xlabel("% des series (triees par volume decroissant)")
    ax.set_ylabel("% du volume cumule")
    ax.set_title("Courbe de concentration du volume (Pareto)")
    savefig(fig, "09_pareto_volume.png")
    log("")


# ---------------------------------------------------------------------------
# 7. Prix
# ---------------------------------------------------------------------------
def price_analysis(sales, prices):
    log("## 7. Analyse des prix\n")

    item_cat = sales[["item_id", "cat_id"]].drop_duplicates()
    prices_cat = prices.merge(item_cat, on="item_id", how="left")

    log(f"- prix : min={prices['sell_price'].min():.2f}, median={prices['sell_price'].median():.2f}, "
        f"max={prices['sell_price'].max():.2f}, moyenne={prices['sell_price'].mean():.2f}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    cats = sorted(prices_cat["cat_id"].dropna().unique())
    data = [prices_cat.loc[prices_cat["cat_id"] == c, "sell_price"].dropna().values for c in cats]
    bp = ax.boxplot(data, tick_labels=cats, showfliers=False, patch_artist=True)
    for patch, color in zip(bp["boxes"], CAT_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel("prix ($)")
    ax.set_title("Distribution des prix par categorie (hors valeurs extremes)")
    savefig(fig, "10_price_by_category.png")

    # price change frequency per item-store
    n_price_points = prices.groupby(["store_id", "item_id"], observed=True)["sell_price"].nunique()
    log(f"- nombre de niveaux de prix distincts par serie (produit x magasin) : "
        f"moyenne={n_price_points.mean():.1f}, mediane={n_price_points.median():.0f}, "
        f"{(n_price_points == 1).mean()*100:.1f}% des series n'ont jamais change de prix")

    # release timing: first wm_yr_wk with a price per item_id (any store)
    first_week = prices.groupby("item_id", observed=True)["wm_yr_wk"].min()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(first_week.values, bins=40, color=BLUE)
    ax.set_xlabel("semaine (wm_yr_wk) de premiere mise en vente")
    ax.set_title("Repartition des dates de lancement des produits")
    savefig(fig, "11_item_release_timing.png")
    n_before_start = (first_week == first_week.min()).sum()
    log(f"- {n_before_start} produits ({n_before_start/len(first_week)*100:.1f}%) sont deja en vente des la "
        f"premiere semaine disponible dans les donnees ; le reste du catalogue est introduit progressivement "
        f"(catalogue vivant, pas figé)")
    log("")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_eda(data_dir, out_dir):
    """Lance l'exploration complète ; écrit les figures et EDA_summary.md dans out_dir."""
    global DATA_DIR, OUT_DIR
    DATA_DIR, OUT_DIR = str(data_dir), str(out_dir)
    os.makedirs(OUT_DIR, exist_ok=True)
    REPORT_LINES.clear()
    _run()


def main():
    run_eda(DATA_DIR, OUT_DIR)


def _run():
    calendar, sales, d_cols, prices = load_data()
    explore_hierarchy(sales)
    ts, cal_idx = total_series_and_seasonality(calendar, sales, d_cols)
    calendar_effects(calendar, ts, cal_idx)
    zero_frac, total_vol = intermittency_analysis(sales, d_cols)
    pareto_analysis(sales, total_vol)
    price_analysis(sales, prices)

    log("## Synthese : implications pour la modelisation\n")
    log(textwrap.dedent("""\
        - La demande est fortement intermittente/erratique pour une large part des 30 490 series
          (voir classification Syntetos-Boylan) : les modeles ETS/ARIMA classiques ne sont pas adaptes
          a toutes les series, des approches type Croston/ADIDA, agregation temporelle, ou modeles
          ML globaux (LightGBM avec features hierarchiques) sont a privilegier pour les series
          intermittentes/lumpy.
        - Le volume est tres concentre (Pareto) : un petit sous-ensemble de series pese l'essentiel du
          volume - prioriser la precision sur ce sous-ensemble a un impact disproportionne sur le WAPE
          global.
        - Effets calendaires marques (SNAP, evenements, saisonnalite hebdo/mensuelle) : ces variables
          exogenes doivent etre integrees comme regressors/features plutot que laissees a un modele
          univarie pur.
        - Le catalogue de produits n'est pas statique (introductions progressives) : un modele doit
          gerer les series courtes/nouvelles differemment des series matures (cold start).
        - Les prix varient dans le temps et par magasin : un signal prix/promotion est disponible et
          correle probablement aux pics de ventes (a creuser en cross-analyse prix x quantite).
    """))

    report_path = os.path.join(OUT_DIR, "EDA_summary.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Exploration M5 Forecasting - Rapport de synthese\n\n")
        f.write("\n".join(REPORT_LINES))
    print(f"\nRapport complet ecrit dans : {report_path}")


if __name__ == "__main__":
    main()
