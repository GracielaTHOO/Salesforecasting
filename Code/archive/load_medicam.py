"""
Loader Medic'AM — transforme les fichiers Excel "par type de prescripteur,
série mensuelle" (format large : 1 ligne par CIP13, colonnes répétées par mois)
en format long (1 ligne par CIP13 x mois), prêt à être agrégé et branché sur
forecast_pipeline.py.

USAGE (un seul fichier) :
    from load_medicam import charger_fichier_medicam, agreger_par_atc2

    long_df = charger_fichier_medicam("chemin/fichier.xls")   # détecte la feuille automatiquement
    serie_r05 = agreger_par_atc2(long_df, code_atc2="R05")     # -> date, y

USAGE (plusieurs fichiers semestriels 2022-2025) :
    from load_medicam import consolider_fichiers, agreger_par_atc2

    long_df = consolider_fichiers([
        "2022-01-a-06_medicam...xls",
        "2022-07-a-12_medicam...xls",
        "2023-01-a-06_medicam...xls",
        ...
    ])
    serie_r05 = agreger_par_atc2(long_df, code_atc2="R05")

En ligne de commande, voir build_series.py pour un usage direct fichier -> CSV.
"""

import re
import glob
import pandas as pd


def _detecter_feuille(path, prescripteur="tous"):
    """Détecte automatiquement le nom de la feuille 'série mensuelle' quel que
    soit le millésime (ex: MedicAM_2022mois_tous_presc, MedicAM_2023mois_tous_presc...).

    prescripteur : "tous" | "ville" | "hopital"
    """
    suffixe = {"tous": "tous_presc", "ville": "presc_ville", "hopital": "presc_hopital"}[prescripteur]
    xls = pd.ExcelFile(path)
    candidates = [s for s in xls.sheet_names if "mois" in s.lower() and suffixe in s.lower()]
    if not candidates:
        raise ValueError(
            f"Aucune feuille '{suffixe}' trouvée dans {path}. Feuilles disponibles : {xls.sheet_names}"
        )
    return candidates[0]


def _normaliser_colonnes(cols):
    """Les en-têtes Excel contiennent des \\n et espaces irréguliers ('ATC 2' vs 'ATC2')."""
    return [re.sub(r"\s+", " ", str(c)).strip() for c in cols]


def charger_fichier_medicam(path, sheet=None, prescripteur="tous"):
    """Lit une feuille Medic'AM au format large et la transforme en format long.

    - sheet : nom exact de la feuille. Si None, détection automatique par
      millésime (fonctionne pour 2022, 2023, 2024, 2025...).
    - prescripteur : "tous" | "ville" | "hopital" (utilisé seulement si sheet=None)

    Retourne un DataFrame avec une ligne par CIP13 x mois :
        cip13, nom_court, produit, code_ephmra, classe_ephmra,
        code_atc, classe_atc, code_atc2, libelle_atc2,
        date, base_remboursement, nb_boites, montant_rembourse
    """
    if sheet is None:
        sheet = _detecter_feuille(path, prescripteur)
    df = pd.read_excel(path, sheet_name=sheet)
    df.columns = _normaliser_colonnes(df.columns)

    cols_id = {
        "CIP13": "cip13",
        "NOM COURT": "nom_court",
        "PRODUIT": "produit",
        "Code EphMRA": "code_ephmra",
        "Classe EphMRA": "classe_ephmra",
        "Code ATC": "code_atc",
        "Classe ATC": "classe_atc",
        "Code ATC 2": "code_atc2",
        "Libellé ATC 2": "libelle_atc2",
    }
    df = df.rename(columns=cols_id)
    id_vars = list(cols_id.values())

    # Repère les colonnes mensuelles du type "Nombre de boites remboursées 2022-07"
    pattern = re.compile(r"^(Base de remboursement|Nombre de boites remboursées|Montant remboursé) (\d{4}-\d{2})$")
    mois_trouves = sorted({m.group(2) for c in df.columns if (m := pattern.match(c))})

    blocs = []
    for mois in mois_trouves:
        sous_cols = {
            f"Base de remboursement {mois}": "base_remboursement",
            f"Nombre de boites remboursées {mois}": "nb_boites",
            f"Montant remboursé {mois}": "montant_rembourse",
        }
        manquantes = [c for c in sous_cols if c not in df.columns]
        if manquantes:
            continue
        bloc = df[id_vars + list(sous_cols.keys())].rename(columns=sous_cols)
        bloc["date"] = pd.to_datetime(mois + "-01")
        blocs.append(bloc)

    long_df = pd.concat(blocs, ignore_index=True)
    long_df["nb_boites"] = pd.to_numeric(long_df["nb_boites"], errors="coerce").fillna(0)
    return long_df


def consolider_fichiers(paths, prescripteur="tous"):
    """Charge et concatène plusieurs fichiers Medic'AM (ex: semestriels 2022 à 2025)
    en une seule série longue continue. Dédoublonne automatiquement les mois qui
    apparaîtraient dans deux fichiers (ex: fichier annuel + semestriels qui se
    chevauchent) en gardant la première occurrence.

    paths : liste de chemins, ou pattern glob (ex: "data/*serie-mensuelle*.xls")
    """
    if isinstance(paths, str):
        paths = sorted(glob.glob(paths))

    dfs = []
    for p in paths:
        try:
            dfs.append(charger_fichier_medicam(p, prescripteur=prescripteur))
        except Exception as e:
            print(f"[attention] Fichier ignoré ({p}) : {e}")

    if not dfs:
        raise ValueError("Aucun fichier n'a pu être chargé.")

    long_df = pd.concat(dfs, ignore_index=True)
    avant = len(long_df)
    long_df = long_df.drop_duplicates(subset=["cip13", "date"], keep="first")
    if avant != len(long_df):
        print(f"[info] {avant - len(long_df)} lignes en doublon (mois présents dans plusieurs fichiers) supprimées.")

    long_df = long_df.sort_values(["cip13", "date"]).reset_index(drop=True)
    print(f"[ok] {len(paths)} fichier(s) consolidé(s) -> {long_df['date'].nunique()} mois, "
          f"de {long_df['date'].min().date()} à {long_df['date'].max().date()}")
    return long_df


def agreger_par_atc2(long_df, code_atc2, metrique="nb_boites"):
    """Agrège toutes les lignes d'une classe ATC2 donnée (ex: 'R05') en série mensuelle.
    Retourne un DataFrame à 2 colonnes (date, y), directement compatible avec
    forecast_pipeline.py."""
    sous = long_df[long_df["code_atc2"] == code_atc2]
    serie = sous.groupby("date")[metrique].sum().reset_index()
    serie = serie.rename(columns={metrique: "y"}).sort_values("date")
    return serie


def lister_classes_atc2(long_df):
    """Utilitaire pour explorer les classes disponibles, triées par volume total."""
    return (
        long_df.groupby(["code_atc2", "libelle_atc2"])["nb_boites"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )


if __name__ == "__main__":
    import sys

    paths = sys.argv[1:] if len(sys.argv) > 1 else [
        "/mnt/project/202207a12_medicampartypedeprescripteur_seriemensuelle.xls"
    ]
    long_df = consolider_fichiers(paths)
    print("\nTop 10 classes ATC2 par volume :")
    print(lister_classes_atc2(long_df).head(10).to_string(index=False))
