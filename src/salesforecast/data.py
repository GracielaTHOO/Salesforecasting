"""Chargement du jeu M5 et générateur de données synthétiques au même format.

Le jeu M5 (compétition Kaggle « M5 Forecasting - Accuracy », 2020) contient
les ventes journalières de 3 049 produits dans 10 magasins Walmart (CA, TX, WI)
du 2011-01-29 au 2016-05-22 (1 941 jours), soit 30 490 séries.

Fichiers attendus dans le dossier de données :
    calendar.csv, sales_train_evaluation.csv, sell_prices.csv

Le générateur `make_synthetic_m5` écrit trois fichiers au même format, avec
une demande simulée (saisonnalités hebdo et annuelle, effet prix, SNAP,
lancements de produits, demande intermittente). Il sert aux tests, à la CI et
à une démo qui tourne en quelques secondes sans télécharger 450 Mo.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

M5_START = "2011-01-29"
M5_DAYS = 1941
STATES = ("CA", "TX", "WI")
ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


@dataclass
class M5Data:
    calendar: pd.DataFrame
    sales: pd.DataFrame
    prices: pd.DataFrame

    @property
    def d_cols(self) -> list[str]:
        return [c for c in self.sales.columns if c.startswith("d_")]


def normalize_calendar(calendar: pd.DataFrame) -> pd.DataFrame:
    """Ajoute la colonne `d` (d_1, d_2...) si elle manque.

    Le miroir public Nixtla de calendar.csv n'a pas cette colonne ; les jours
    sont numérotés à partir du 2011-01-29, comme dans le fichier Kaggle.
    """
    calendar = calendar.sort_values("date").reset_index(drop=True)
    if "d" not in calendar.columns:
        start = pd.Timestamp(M5_START)
        if pd.Timestamp(calendar["date"].iloc[0]) != start:
            raise ValueError(f"calendar.csv doit commencer le {M5_START}")
        calendar.insert(6, "d", [f"d_{i + 1}" for i in range(len(calendar))])
    return calendar


def load_m5(data_dir: str | Path) -> M5Data:
    """Charge les trois fichiers M5 avec des types compacts."""
    data_dir = Path(data_dir)
    missing = [
        f
        for f in ("calendar.csv", "sales_train_evaluation.csv", "sell_prices.csv")
        if not (data_dir / f).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Fichiers manquants dans {data_dir} : {', '.join(missing)}. "
            "Lancer `python -m salesforecast synth` pour une démo, ou "
            "`bash scripts/download_m5.sh` pour les vraies données."
        )

    calendar = normalize_calendar(pd.read_csv(data_dir / "calendar.csv", parse_dates=["date"]))
    sales = pd.read_csv(
        data_dir / "sales_train_evaluation.csv",
        dtype={c: "category" for c in ID_COLS},
    )
    d_cols = [c for c in sales.columns if c.startswith("d_")]
    sales[d_cols] = sales[d_cols].astype(np.int16)
    prices = pd.read_csv(
        data_dir / "sell_prices.csv",
        dtype={"store_id": "category", "item_id": "category", "wm_yr_wk": "int32", "sell_price": "float32"},
    )
    return M5Data(calendar=calendar, sales=sales, prices=prices)


def store_daily(data: M5Data) -> pd.DataFrame:
    """Ventes journalières agrégées par magasin, au format long (unique_id, ds, y)."""
    d_cols = data.d_cols
    by_store = data.sales.groupby("store_id", observed=True)[d_cols].sum().T
    by_store.index = data.calendar.set_index("d").loc[by_store.index, "date"].to_numpy()
    long = by_store.stack().reset_index()
    long.columns = ["ds", "unique_id", "y"]
    long["unique_id"] = long["unique_id"].astype(str)
    long["y"] = long["y"].astype(float)
    return long.sort_values(["unique_id", "ds"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Données synthétiques
# ---------------------------------------------------------------------------
def make_calendar(n_days: int = M5_DAYS, start: str = M5_START, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days, freq="D")
    # semaine Walmart : commence le samedi ; wday M5 : 1 = samedi ... 7 = vendredi
    wday = ((dates.dayofweek + 2) % 7) + 1
    week_idx = np.arange(n_days) // 7
    cal = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11101 + week_idx,
            "weekday": dates.day_name(),
            "wday": wday,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{i + 1}" for i in range(n_days)],
        }
    )
    events = {(12, 25): ("Christmas", "National"), (7, 4): ("IndependenceDay", "National"),
              (2, 14): ("ValentinesDay", "Cultural"), (10, 31): ("Halloween", "Cultural")}
    md = list(zip(dates.month, dates.day))
    cal["event_name_1"] = [events.get(k, (None, None))[0] for k in md]
    cal["event_type_1"] = [events.get(k, (None, None))[1] for k in md]
    # quelques événements sportifs aléatoires
    sport = rng.random(n_days) < 0.01
    cal.loc[sport & cal["event_name_1"].isna(), ["event_name_1", "event_type_1"]] = ["SuperBowl", "Sporting"]
    cal["event_name_2"] = None
    cal["event_type_2"] = None
    # SNAP : 10 jours par mois, à des dates différentes selon l'état
    for i, s in enumerate(STATES):
        cal[f"snap_{s}"] = ((dates.day >= 1 + 3 * i) & (dates.day < 11 + 3 * i)).astype(int)
    return cal


def make_synthetic_m5(
    out_dir: str | Path,
    n_items: int = 60,
    stores: tuple[str, ...] = ("CA_1", "CA_2", "TX_1", "WI_1"),
    n_days: int = M5_DAYS,
    seed: int = 42,
) -> Path:
    """Écrit calendar.csv, sales_train_evaluation.csv et sell_prices.csv simulés."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    cal = make_calendar(n_days=n_days, seed=seed)
    dates = pd.DatetimeIndex(pd.to_datetime(cal["date"]))
    t = np.arange(n_days)
    n_weeks = int(cal["wm_yr_wk"].nunique())
    week_of_day = (cal["wm_yr_wk"] - cal["wm_yr_wk"].min()).to_numpy()

    cats = {"FOODS": 3, "HOUSEHOLD": 2, "HOBBIES": 2}
    dept_list = [(c, f"{c}_{k + 1}") for c, n in cats.items() for k in range(n)]
    weekly = np.array([1.25, 1.30, 1.05, 0.90, 0.85, 0.88, 1.00])  # sam, dim, lun, ...
    weekly_by_day = weekly[(cal["wday"].to_numpy() - 1)]
    annual = 1 + 0.12 * np.sin(2 * np.pi * (dates.dayofyear.to_numpy() - 80) / 365.25)
    christmas = np.where((dates.month == 12) & (dates.day == 25), 0.02, 1.0)

    items = []
    for i in range(n_items):
        cat, dept = dept_list[i % len(dept_list)]
        items.append(
            {
                "item_id": f"{dept}_{i + 1:03d}",
                "dept_id": dept,
                "cat_id": cat,
                "base": float(rng.lognormal(mean=-0.3 if cat != "FOODS" else 0.6, sigma=0.9)),
                "trend": float(rng.normal(0, 0.15)),
                "release": int(rng.choice([0, 0, 0, int(rng.integers(100, n_days - 400))])),
                "price": float(np.round(rng.uniform(1, 20), 2)),
                "elasticity": float(rng.uniform(1.0, 2.5)),
            }
        )

    sales_rows, price_rows = [], []
    for store in stores:
        state = store.split("_")[0]
        store_level = rng.uniform(0.7, 1.4)
        snap = cal[f"snap_{state}"].to_numpy()
        # rupture de niveau (ex. agrandissement d'un magasin) à une date aléatoire
        shift_day = int(rng.integers(n_days // 3, 2 * n_days // 3))
        level_shift = np.where(t >= shift_day, rng.uniform(0.85, 1.25), 1.0)
        for it in items:
            # prix hebdomadaire avec promotions ponctuelles (-10 % à -30 %)
            promo = rng.random(n_weeks) < 0.08
            weekly_price = it["price"] * np.where(promo, rng.uniform(0.7, 0.9, n_weeks), 1.0)
            weekly_price = np.round(weekly_price, 2)
            first_week = week_of_day[it["release"]]
            price_rows.append(
                pd.DataFrame(
                    {
                        "store_id": store,
                        "item_id": it["item_id"],
                        "wm_yr_wk": 11101 + np.arange(first_week, n_weeks),
                        "sell_price": weekly_price[first_week:],
                    }
                )
            )
            price_day = weekly_price[week_of_day]
            price_effect = (price_day / it["price"]) ** (-it["elasticity"])
            trend = np.exp(it["trend"] * t / 365.25)
            snap_effect = 1 + (0.25 if it["cat_id"] == "FOODS" else 0.03) * snap
            lam = (
                it["base"] * store_level * weekly_by_day * annual * christmas
                * trend * level_shift * price_effect * snap_effect
            )
            # sur-dispersion (gamma-Poisson) pour reproduire une demande irrégulière
            lam = lam * rng.gamma(shape=2.0, scale=0.5, size=n_days)
            y = rng.poisson(lam)
            y[: it["release"]] = 0
            sales_rows.append(
                (f"{it['item_id']}_{store}_evaluation", it["item_id"], it["dept_id"],
                 it["cat_id"], store, state, y.astype(np.int16))
            )

    meta = pd.DataFrame([r[:6] for r in sales_rows], columns=ID_COLS)
    values = pd.DataFrame(np.stack([r[6] for r in sales_rows]), columns=[f"d_{i + 1}" for i in range(n_days)])
    sales = pd.concat([meta, values], axis=1)

    cal.to_csv(out_dir / "calendar.csv", index=False)
    sales.to_csv(out_dir / "sales_train_evaluation.csv", index=False)
    pd.concat(price_rows, ignore_index=True).to_csv(out_dir / "sell_prices.csv", index=False)
    return out_dir
