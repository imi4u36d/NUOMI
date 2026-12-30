#!/usr/bin/env bash
#
# Prepare the NUOMI engine runtime: clone apple/ml-flito into vendor/ml-flito
# and install its macOS pixi environment (the demo-only `infer` environment).
#
# Model weights (~8 GB) are NOT downloaded here: the demo fetches them on its
# first start, so run scripts/warmup.sh (or start the engine once) beforehand
# if you don't want the first start to wait for the download.

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ML_FLITO="${ML_FLITO_DIR:-$ROOT/vendor/ml-flito}"
PIXI_ENV="${PIXI_ENV:-infer}"
REPO="https://github.com/apple-aiml-research/ml-flito.git"

if [[ ! -d "$ML_FLITO/.git" ]]; then
  mkdir -p "$(dirname -- "$ML_FLITO")"
  echo "==> Cloning $REPO -> $ML_FLITO"
  git clone --depth 1 --recurse-submodules --shallow-submodules "$REPO" "$ML_FLITO"
fi

PATCH="$ROOT/scripts/patches/ml-flito-warmup.patch"
if [[ -f "$PATCH" ]] && ! grep -q -- "--no_generation_warmup" "$ML_FLITO/demos/flito/fastapi_flito_demo.py"; then
  echo "==> Applying NUOMI warmup patch to $ML_FLITO"
  git -C "$ML_FLITO" apply "$PATCH"
fi

echo "==> Installing the $PIXI_ENV pixi environment in $ML_FLITO"
cd "$ML_FLITO"
PIXI_ENV="$PIXI_ENV" bash env/setup_mac.sh

printf '\nNUOMI runtime ready.\n'
printf 'Next:\n  %s/bin/nuomi serve --port 8500\n' "$ROOT"
printf '  (optional) %s/scripts/warmup.sh   # download the ~8 GB checkpoints now\n' "$ROOT"
