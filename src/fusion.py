"""Fusion de deux lectures OCR (Tesseract + EasyOCR) avec la base de fournisseurs connus.

Le même modèle LightGBM extrait les champs à partir de chaque lecture. Ensuite, pour chaque champ :
  - entreprise / adresse : si une des deux valeurs correspond à un fournisseur connu,
    on garde la fiche qui ressemble le plus (orthographe exacte de la fiche) ;
  - sinon (et pour la date et le total) : la valeur dont le modèle est le plus sûr ;
  - si une lecture n'a rien trouvé, on prend l'autre.
Utilisé à l'identique par l'application (src/pipeline.py) et par l'évaluation (scripts/eval_easyocr.py).
"""
from __future__ import annotations

from .known_merchants import KnownMerchants

FIELDS = ["company", "date", "address", "total"]


def fuse(readings: dict[str, tuple[dict, dict]], km: KnownMerchants | None) -> tuple[dict, dict, dict]:
    """readings = {"tesseract": (champs, confiances), "easyocr": (champs, confiances)}.

    Renvoie (champs, confiance par champ, origine par champ). L'origine vaut
    "tesseract", "easyocr", ou "fiche connue (tesseract)" / "fiche connue (easyocr)".
    """
    norm = {}
    for name, (fields, _) in readings.items():
        norm[name] = km.normalize(fields) if km else (fields, {})
    out, conf, origin = {}, {}, {}
    for f in FIELDS:
        snapped = [(norm[n][1][f], n) for n in readings if f in norm[n][1]]
        if f in ("company", "address") and snapped:
            _, n = max(snapped)  # la lecture qui ressemble le plus à une fiche connue
            out[f], origin[f] = norm[n][0][f], f"fiche connue ({n})"
        else:
            cands = [(readings[n][1].get(f, 0.0), n) for n in readings if readings[n][0].get(f)]
            if not cands:
                out[f], origin[f] = "", ""
                conf[f] = 0.0
                continue
            _, n = max(cands)
            out[f], origin[f] = readings[n][0][f], n
        conf[f] = readings[n][1].get(f, 0.0)
    return out, conf, origin
