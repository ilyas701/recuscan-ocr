"""Métriques d'évaluation (protocole SROIE Task 3).

Pour chaque champ :
  - une prédiction est correcte si elle est EXACTEMENT égale à la vérité
    (après mise en majuscules et normalisation des espaces) ;
  - précision = correctes / prédictions non vides ;
  - rappel    = correctes / vérités non vides ;
  - F1        = moyenne harmonique des deux.
On donne aussi la similarité moyenne caractère par caractère (plus indulgente),
utile pour voir si une erreur vient d'un mauvais choix de ligne ou d'une faute d'OCR.
"""
from __future__ import annotations

import pandas as pd
from rapidfuzz import fuzz

from .common import FIELDS, load_label, norm


def score(preds: dict[str, dict], keys: list[str]) -> pd.DataFrame:
    rows = []
    for f in FIELDS:
        tp = n_pred = n_true = 0
        sims = []
        for k in keys:
            truth = norm(load_label(k)[f])
            pred = norm(preds.get(k, {}).get(f, ""))
            n_true += bool(truth)
            n_pred += bool(pred)
            tp += bool(pred) and pred == truth
            sims.append(fuzz.ratio(pred, truth) / 100 if truth else float(not pred))
        p = tp / n_pred if n_pred else 0.0
        r = tp / n_true if n_true else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"champ": f, "precision": p, "rappel": r, "f1": f1, "similarite": sum(sims) / len(sims)})
    df = pd.DataFrame(rows).set_index("champ")
    df.loc["moyenne"] = df.mean()
    return df.round(3)


def per_document(preds: dict[str, dict], keys: list[str]) -> pd.DataFrame:
    rows = []
    for k in keys:
        lab = load_label(k)
        row = {"key": k}
        for f in FIELDS:
            row[f"{f}_vrai"] = lab[f]
            row[f"{f}_pred"] = preds.get(k, {}).get(f, "")
            row[f"{f}_ok"] = norm(lab[f]) == norm(row[f"{f}_pred"])
        rows.append(row)
    return pd.DataFrame(rows)
