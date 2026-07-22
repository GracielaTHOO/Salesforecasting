"""
Génère un rapport HTML autonome (chiffres clés + graphiques) à partir des
résultats du pipeline — un seul fichier à ouvrir dans un navigateur, à
partager tel quel (images encodées en base64, aucune dépendance externe).

Palette et specs de graphique : charte dataviz du projet (ordre catégoriel
fixe, jamais de double axe, libellés directs, légende dès 2 séries).
"""

import base64
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BLEU = "#2a78d6"
AQUA = "#1baf7a"
JAUNE = "#eda100"
VIOLET = "#4a3aa7"
GRIS_MUET = "#898781"
GRIS_BASELINE = "#c3c2b7"
ENCRE_PRIMAIRE = "#0b0b0b"
ENCRE_SECONDAIRE = "#52514e"
GRILLE = "#e1e0d9"
SURFACE = "#fcfcfb"

ORDRE_SEGMENTS = ["smooth", "erratic", "intermittent", "lumpy", "inactif_ou_rare"]
COULEUR_SEGMENT = {
    "smooth": BLEU, "erratic": JAUNE, "intermittent": AQUA,
    "lumpy": VIOLET, "inactif_ou_rare": GRIS_MUET,
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.edgecolor": GRILLE,
    "axes.labelcolor": ENCRE_SECONDAIRE,
    "text.color": ENCRE_PRIMAIRE,
    "xtick.color": ENCRE_SECONDAIRE,
    "ytick.color": ENCRE_SECONDAIRE,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
})


def _fig_vers_base64(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def graphique_segments(profils):
    compte = profils["profil"].value_counts()
    volume = profils.groupby("profil")["quantite_totale"].sum()
    segments = [s for s in ORDRE_SEGMENTS if s in compte.index]

    part_articles = [compte.get(s, 0) / compte.sum() * 100 for s in segments]
    part_volume = [volume.get(s, 0) / volume.sum() * 100 for s in segments]

    x = range(len(segments))
    largeur = 0.32
    fig, ax = plt.subplots(figsize=(6.5, 4))
    b1 = ax.bar([i - largeur / 2 for i in x], part_articles, width=largeur, color=BLEU, label="Part des articles")
    b2 = ax.bar([i + largeur / 2 for i in x], part_volume, width=largeur, color=AQUA, label="Part du volume vendu")
    ax.set_xticks(list(x))
    ax.set_xticklabels(segments)
    ax.set_ylabel("%")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRILLE, linewidth=1)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=8, color=ENCRE_SECONDAIRE)
    ax.set_title("Répartition du catalogue par profil de demande", fontsize=11, loc="left", color=ENCRE_PRIMAIRE)
    fig.tight_layout()
    return _fig_vers_base64(fig)


def _tronquer(libelle, n=42):
    libelle = str(libelle)
    return libelle if len(libelle) <= n else libelle[:n].rstrip() + "…"


def graphique_top_produits(catalogue, n=15):
    top = catalogue.nlargest(n, "prevision_mois").iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    bars = ax.barh(top["libelle"].map(_tronquer), top["prevision_mois"], color=BLEU)
    ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=8, color=ENCRE_SECONDAIRE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.grid(True, color=GRILLE, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_xlabel("Unités prévues / mois")
    ax.set_title(f"Top {n} produits — prévision mensuelle", fontsize=11, loc="left", color=ENCRE_PRIMAIRE)
    fig.tight_layout()
    return _fig_vers_base64(fig)


def graphique_backtest(backtest_df, horizon="mois"):
    df = backtest_df[backtest_df["horizon"] == horizon]
    lignes = []
    for segment in ORDRE_SEGMENTS[:4]:  # inactif_ou_rare n'est jamais backtesté (pas de modèle)
        sous = df[df["segment"] == segment]
        if sous.empty:
            continue
        baseline = sous[sous["modele"] == "SeasonalNaive"]["wape"]
        modeles = sous[sous["modele"] != "SeasonalNaive"]
        if modeles.empty or baseline.empty:
            continue
        meilleur = modeles.loc[modeles["wape"].idxmin()]
        lignes.append((segment, baseline.iloc[0], meilleur["modele"], meilleur["wape"]))

    if not lignes:
        return None

    segments = [l[0] for l in lignes]
    wape_baseline = [l[1] * 100 for l in lignes]
    wape_modele = [l[3] * 100 for l in lignes]
    noms_modeles = [l[2] for l in lignes]

    x = range(len(segments))
    largeur = 0.32
    fig, ax = plt.subplots(figsize=(6.5, 4))
    b1 = ax.bar([i - largeur / 2 for i in x], wape_baseline, width=largeur,
                color=GRIS_BASELINE, label="Baseline (SeasonalNaive)")
    b2 = ax.bar([i + largeur / 2 for i in x], wape_modele, width=largeur, color=BLEU, label="Modèle retenu")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{s}\n({m})" for s, m in zip(segments, noms_modeles)], fontsize=8)
    ax.set_ylabel("WAPE % (plus bas = mieux)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRILLE, linewidth=1)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.0f%%", padding=2, fontsize=8, color=ENCRE_SECONDAIRE)
    ax.set_title(f"Backtest : modèle retenu vs baseline — horizon {horizon}",
                 fontsize=11, loc="left", color=ENCRE_PRIMAIRE)
    fig.tight_layout()
    return _fig_vers_base64(fig)


def generer_rapport(outdir, nom_base, date_fin, profils, catalogue, backtest_df=None, alerte_fraicheur=None):
    n_articles_actifs = int((profils["profil"] != "inactif_ou_rare").sum())
    total_jour = catalogue["prevision_jour"].sum()
    total_semaine = catalogue["prevision_semaine"].sum()
    total_mois = catalogue["prevision_mois"].sum()

    img_segments = graphique_segments(profils)
    img_top = graphique_top_produits(catalogue)
    img_backtest = graphique_backtest(backtest_df) if backtest_df is not None else None

    badge = (
        f'<div class="badge badge-warn">⚠ {alerte_fraicheur}</div>' if alerte_fraicheur
        else '<div class="badge badge-ok">Données à jour</div>'
    )

    lignes_table = "".join(
        f"<tr><td>{r.libelle}</td><td>{r.segment}</td>"
        f"<td>{r.prevision_jour:.1f}</td><td>{r.prevision_semaine:.1f}</td><td>{r.prevision_mois:.1f}</td></tr>"
        for r in catalogue.head(50).itertuples()
    )

    bloc_backtest = f'<img src="data:image/png;base64,{img_backtest}" alt="Backtest modèle vs baseline">' if img_backtest else ""

    html = f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<title>Prévisions — {nom_base}</title>
<style>
  body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background:#f9f9f7; color:#0b0b0b; margin:0; padding:32px; }}
  h1 {{ font-size:20px; margin-bottom:4px; }}
  h2 {{ font-size:15px; margin-top:8px; }}
  .sous-titre {{ color:#52514e; font-size:13px; margin-bottom:16px; }}
  .badge {{ display:inline-block; padding:4px 10px; border-radius:6px; font-size:12px; margin-bottom:24px; }}
  .badge-ok {{ background:#e3f6e3; color:#006300; }}
  .badge-warn {{ background:#fdecd7; color:#7a4a00; }}
  .tuiles {{ display:flex; gap:16px; margin-bottom:32px; flex-wrap:wrap; }}
  .tuile {{ background:#fcfcfb; border:1px solid #e1e0d9; border-radius:8px; padding:16px 20px; min-width:160px; }}
  .tuile .label {{ font-size:12px; color:#898781; margin-bottom:6px; }}
  .tuile .valeur {{ font-size:26px; font-weight:600; }}
  .graphiques {{ display:flex; flex-wrap:wrap; gap:24px; margin-bottom:32px; }}
  .graphiques img {{ max-width:100%; border:1px solid #e1e0d9; border-radius:8px; background:#fcfcfb; }}
  table {{ border-collapse:collapse; width:100%; font-size:13px; }}
  th, td {{ text-align:left; padding:6px 10px; border-bottom:1px solid #e1e0d9; }}
  th {{ color:#898781; font-weight:500; font-size:12px; }}
  td:nth-child(n+3) {{ font-variant-numeric: tabular-nums; text-align:right; }}
  th:nth-child(n+3) {{ text-align:right; }}
</style></head>
<body>
  <h1>Prévisions de ventes — base {nom_base}</h1>
  <div class="sous-titre">Historique jusqu'au {date_fin} · généré le {pd.Timestamp.now():%d/%m/%Y %H:%M}</div>
  {badge}
  <div class="tuiles">
    <div class="tuile"><div class="label">Articles actifs</div><div class="valeur">{n_articles_actifs:,}</div></div>
    <div class="tuile"><div class="label">Prévision jour suivant</div><div class="valeur">{total_jour:,.0f}</div></div>
    <div class="tuile"><div class="label">Prévision semaine</div><div class="valeur">{total_semaine:,.0f}</div></div>
    <div class="tuile"><div class="label">Prévision mois</div><div class="valeur">{total_mois:,.0f}</div></div>
  </div>
  <div class="graphiques">
    <img src="data:image/png;base64,{img_segments}" alt="Répartition par segment">
    <img src="data:image/png;base64,{img_top}" alt="Top produits">
    {bloc_backtest}
  </div>
  <h2>Détail (top 50 par prévision mensuelle)</h2>
  <table>
    <thead><tr><th>Produit</th><th>Segment</th><th>Jour</th><th>Semaine</th><th>Mois</th></tr></thead>
    <tbody>{lignes_table}</tbody>
  </table>
</body></html>"""

    out = Path(outdir) / "rapport.html"
    out.write_text(html, encoding="utf-8")
    return out
