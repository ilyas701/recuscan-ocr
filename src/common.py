"""Chemins, split train/test fixe et utilitaires partagés."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "sroie"
CACHE = ROOT / "data" / "cache"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIELDS = ["company", "date", "address", "total"]
SEED = 42
N_TEST = 126  # 20 % des 626 reçus annotés


def all_keys() -> list[str]:
    return sorted(p.stem for p in (DATA / "key").glob("*.json"))


def split_keys() -> tuple[list[str], list[str]]:
    """Split fixe et reproductible, identique pour TOUTES les méthodes comparées."""
    keys = all_keys()
    rng = random.Random(SEED)
    shuffled = keys[:]
    rng.shuffle(shuffled)
    test = sorted(shuffled[:N_TEST])
    train = sorted(shuffled[N_TEST:])
    return train, test


def load_label(key: str) -> dict:
    with open(DATA / "key" / f"{key}.json", encoding="utf-8") as f:
        d = json.load(f)
    return {k: d.get(k, "") for k in FIELDS}


def norm(s: str) -> str:
    """Normalisation utilisée pour comparer prédiction et vérité (comme SROIE : casse + espaces)."""
    return re.sub(r"\s+", " ", str(s).upper()).strip()
