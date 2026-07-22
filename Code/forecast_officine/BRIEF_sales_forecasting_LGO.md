# Sales Forecasting LGO — Brief technique

## Objectif
Construire un service de prévision de ventes intégré à un LGO (Logiciel de Gestion
Officinale), destiné aux pharmacies clientes. But final : **prévoir les ventes par
référence produit (CIP13) × officine, puis en déduire une suggestion de commande
fournisseur** — pas juste un chiffre de prévision.

Chaîne complète : ingestion → segmentation → sélection de modèle → prévision →
conversion en commande (stock de sécurité, point de commande) → restitution dans
le LGO → monitoring / boucle de rétroaction.

## Existant réutilisable (déjà codé, à étendre)
- `diagnostics.py` : paliers de suffisance de données, force de saisonnalité/tendance
  (STL), détection de déviation récente.
- `model_selector.py` : sélection de modèle par backtest rolling-origin, flag de
  biais automatique (seuil actuel 15 %, arbitraire, à recalibrer), génération de
  la prévision finale.
- Discipline de validation : **backtest rolling-origin obligatoire** (jamais de
  split aléatoire sur une série temporelle), métrique **WAPE** (préférée au MAPE,
  robuste aux volumes faibles/nuls), biais signé calculé en complément.
- Principe déjà validé : un modèle qui ne bat pas sa baseline (SeasonalNaive) n'est
  pas retenu, quelle que soit sa sophistication.

## Changement d'échelle vs le cas Medic'AM (labo pharma)
- Granularité : CIP13 × officine (pas classe ATC2 nationale).
- Volume : potentiellement des millions de séries (pas quelques dizaines).
- Fréquence de vente très irrégulière au niveau fin → **intermittence dominante**.
- Objectif de sortie : suggestion de commande actionnable, pas un rapport.
- Recalcul quotidien/hebdomadaire, donc contrainte forte de coût de calcul
  (traitement vectorisé obligatoire, ex. `statsforecast`).

## Segmentation à ajouter : classification Syntetos-Boylan
Calculer pour chaque série **ADI** (intervalle moyen entre ventes non nulles) et
**CV²** (variabilité de la quantité vendue) :

| Profil | Condition | Modèles candidats prioritaires | À exclure |
|---|---|---|---|
| Smooth | ADI<1,32, CV²<0,49 | AutoETS, AutoARIMA, SeasonalNaive | Croston |
| Erratic | ADI<1,32, CV²≥0,49 | AutoETS, Theta, SeasonalNaive | — |
| Intermittent | ADI≥1,32, CV²<0,49 | Croston SBA, TSB, ADIDA | AutoETS/AutoARIMA |
| Lumpy | ADI≥1,32, CV²≥0,49 | TSB, agrégation temporelle puis désagrégation, modèle global ML si volume suffisant | AutoETS/AutoARIMA/MSTL |

Ce classement détermine l'espace de candidats testé par `model_selector.py` —
éviter de tester AutoETS sur des séries fortement intermittentes (dégradation déjà
documentée).

Rappel (déjà validé empiriquement sur Medic'AM) : il faut au moins ~24 mois
d'historique (2 cycles saisonniers complets) pour qu'un modèle saisonnier soit
fiable ; en dessous, repli sur baseline.

## Accès base de données (nouveau, à construire)
Connecteur générique (type SQLAlchemy) mappant le schéma LGO réel vers un format
standard : `(id_serie, date, valeur, métadonnées produit)`.

Données à extraire en priorité :
- historique de ventes par officine × référence (source principale) ;
- état des stocks + historique des ruptures ;
- délais de livraison fournisseurs (lead time) ;
- calendrier promotions / changements de prix ;
- référentiel produit (CIP13, classe thérapeutique, criticité).

Signaux exogènes optionnels (phase ultérieure) : données Medic'AM / épidémiologiques
publiques comme proxy macro pour les classes saisonnières (ex. ORL).

## Logique commande à construire (nouvelle brique, pas encore codée)
- **Stock de sécurité** : dimensionné sur variabilité demande + délai livraison.
- **Point de commande** : demande prévue pendant le lead time + stock de sécurité.
- **Quantité économique de commande** : arbitrage coût commande / stockage /
  conditionnement fournisseur.
- **Niveau de service cible** : différencié par criticité thérapeutique (chronique
  vs confort).
- Sortie attendue par le modèle de prévision : distribution (moyenne + intervalle
  d'incertitude), pas un point unique — nécessaire pour calculer le stock de
  sécurité.

## Décisions encore ouvertes
- Horizon de prévision `h` : à aligner sur le lead time fournisseur réel (pas
  encore figé).
- Seuil de flag de biais (15 % actuellement) : à recalibrer empiriquement,
  probablement différencié par criticité produit.

## Priorité immédiate (Phase 1 — POC)
1. Étendre `diagnostics.py` avec calcul ADI/CV² + classification Syntetos-Boylan.
2. Intégrer Croston/SBA/TSB/ADIDA (`statsforecast.models`) dans `model_selector.py`.
3. Benchmarker sur un échantillon représentatif officine × produit (jeu de données
   réel si accès BDD disponible dès maintenant, sinon jeu public type M5 en
   validation méthodologique).
4. Valider empiriquement le gain des modèles d'intermittence vs baseline
   (SeasonalNaive) sur ce profil de séries, avant tout engagement d'architecture
   à grande échelle.

## Ce qui n'est volontairement pas prioritaire ici
Réconciliation hiérarchique, modèle global ML (LightGBM), monitoring MLOps à
l'échelle : pertinents seulement une fois le POC segmentation + modèles
d'intermittence validé.
