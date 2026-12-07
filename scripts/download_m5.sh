#!/usr/bin/env bash
# Télécharge le jeu M5 (miroir public Nixtla des fichiers de la compétition Kaggle)
# et le décompresse dans data/m5/ (≈ 450 Mo décompressé).
#
# Alternative : télécharger les fichiers depuis Kaggle
# (https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) et copier
# calendar.csv, sales_train_evaluation.csv et sell_prices.csv dans data/m5/.
set -euo pipefail

URL="${M5_URL:-https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip}"
DEST="${1:-data/m5}"

mkdir -p "$DEST"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

echo "Téléchargement de $URL ..."
curl -fL --retry 3 -o "$tmp/m5.zip" "$URL"
sha256sum "$tmp/m5.zip"
unzip -o -j -q "$tmp/m5.zip" '*.csv' -d "$DEST"

for f in calendar.csv sales_train_evaluation.csv sell_prices.csv; do
  test -s "$DEST/$f" || { echo "Fichier manquant : $f" >&2; exit 1; }
done
ls -lh "$DEST"
