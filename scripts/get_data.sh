#!/usr/bin/env bash
# Télécharge le dataset SROIE (version corrigée du dépôt zzzDavid/ICDAR-2019-SROIE, licence MIT)
# et le place dans data/sroie/{img,box,key}.
set -e
cd "$(dirname "$0")/.."
if [ -d data/sroie/img ]; then echo "data/sroie existe déjà"; exit 0; fi
tmp=$(mktemp -d)
git clone --depth 1 https://github.com/zzzDavid/ICDAR-2019-SROIE.git "$tmp/sroie"
mkdir -p data
cp -r "$tmp/sroie/data" data/sroie
rm -rf "$tmp"
echo "OK : $(ls data/sroie/img | wc -l) images"
