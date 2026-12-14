#!/bin/bash
# Download the Schüßler et al. 2026 trained LSTM ensembles (KIT RADAR, CC BY-NC-ND 4.0)
# into weights/ (gitignored). Record: https://doi.org/10.35097/37da9d66y4t27q55 (~1.7 GB total)
# Run from the repo root on SCC:  bash scripts/get_weights.sh
# Login node is fine for this size; wget --continue is not supported by the server, so a
# dropped download restarts from scratch.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p weights && cd weights

URL="https://radar.kit.edu/radar-backend/archives/37da9d66y4t27q55/versions/1/content"
OUT="lstm_ensembles.tar"
if [ ! -s "$OUT" ]; then
  wget --progress=dot:giga -O "$OUT" "$URL"
fi
ls -l "$OUT"
file "$OUT"

# The archive endpoint usually returns a tar; fall back to unzip if it's a zip.
if tar -tf "$OUT" >/dev/null 2>&1; then
  tar -xf "$OUT"
else
  unzip -o "$OUT"
fi
# Unpack the per-model zips (01/02/04 Layers) that come inside.
find . -name '*_Ensemble.zip' -print0 | while IFS= read -r -d '' z; do
  unzip -o -q "$z" -d "$(dirname "$z")"
done
find . -maxdepth 4 | head -50
du -sh .
