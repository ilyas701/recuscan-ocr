"""Pipeline complet d'inférence : fichier (image ou PDF) -> champs structurés (JSON).

Prétraitement -> 2 OCR (Tesseract + EasyOCR) -> features -> LightGBM sur chaque lecture
-> fusion des deux lectures avec la base de fournisseurs connus (src/fusion.py).
Si EasyOCR n'est pas installé, l'application fonctionne avec Tesseract seul.

    python -m src.pipeline chemin/vers/recu.jpg
    python -m src.pipeline chemin/vers/facture.pdf
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .common import MODELS
from .features import add_visual_features
from .fusion import fuse
from .known_merchants import KnownMerchants
from .model import ReceiptExtractor
from .ocr import easyocr_doc, tesseract_doc
from .preprocess import load_pages, load_pages_from_bytes, preprocess

COLORS = {"company": (220, 60, 60), "address": (40, 140, 40), "date": (30, 100, 220), "total": (200, 120, 0)}
_MODEL: ReceiptExtractor | None = None
_KM: KnownMerchants | None = None


def get_model(path: str | Path = MODELS / "extractor.pkl") -> ReceiptExtractor:
    global _MODEL
    if _MODEL is None:
        _MODEL = ReceiptExtractor.load(path)
    return _MODEL


def get_known_merchants(path: str | Path = MODELS / "known_merchants.json") -> KnownMerchants | None:
    global _KM
    if _KM is None and Path(path).exists():
        _KM = KnownMerchants.load(path)
    return _KM


def easyocr_available() -> bool:
    try:
        import easyocr  # noqa: F401
        return True
    except ImportError:
        return False


def _marks(doc: dict, det: dict, field: str) -> list[list[float]]:
    """Boîtes des lignes d'où vient la valeur d'un champ."""
    idx = {"company": det["company_lines"], "address": det["address_lines"],
           "date": [det["date_line"]] if det["date_line"] is not None else [],
           "total": [det["total_line"]] if det["total_line"] is not None else []}[field]
    return [doc["lines"][i]["box"] for i in idx]


def process_page(img: np.ndarray, model: ReceiptExtractor | None = None, use_easyocr: bool = True) -> dict:
    model = model or get_model()
    t0 = time.time()
    gray, info = preprocess(img)                     # phase 1 : prétraitement (gris + redressement)
    docs = {"tesseract": tesseract_doc(img, pre=(gray, info))}   # phase 2a : OCR n°1
    if use_easyocr and easyocr_available():
        docs["easyocr"] = easyocr_doc(gray)          # phase 2a : OCR n°2, sur la même image
    readings, details = {}, {}
    for name, doc in docs.items():
        add_visual_features(doc, gray)               # phase 2b : features visuelles
        fields, det = model.predict(doc, return_details=True)   # phases 3-4 : LightGBM
        readings[name], details[name] = (fields, det["confidence"]), det
    fields, conf, origin = fuse(readings, get_known_merchants())  # fusion + fournisseurs connus
    marks = {}
    for f, o in origin.items():
        src = "easyocr" if "easyocr" in o else "tesseract"
        if o:
            marks[f] = _marks(docs[src], details[src], f)
    return {"fields": fields, "confidence": conf, "origin": origin, "marks": marks, "docs": docs,
            "gray": gray, "angle": info["angle"], "seconds": round(time.time() - t0, 2)}


def merge_pages(pages: list[dict]) -> dict:
    """Résultat final.

    - "pages"    : les champs trouvés sur chaque page ;
    - "document" : pour un document de plusieurs pages (ex. facture PDF dont le total est en page 2),
                   on garde pour chaque champ la page où le modèle est le plus confiant.
    """
    out, conf, src, origin = {}, {}, {}, {}
    for i, p in enumerate(pages):
        for f, v in p["fields"].items():
            c = p["confidence"].get(f, 0.0)
            if v and c > conf.get(f, -1):
                out[f], conf[f], src[f], origin[f] = v, c, i + 1, p["origin"][f]
    for f in ["company", "date", "address", "total"]:
        out.setdefault(f, "")
    per_page = [{"page": i + 1, "fields": p["fields"], "origin": p["origin"],
                 "confidence": {k: round(v, 3) for k, v in p["confidence"].items()},
                 "ocr": list(p["docs"]), "deskew_angle": p["angle"], "seconds": p["seconds"]}
                for i, p in enumerate(pages)]
    return {"document": out, "confidence": {k: round(v, 3) for k, v in conf.items()},
            "source_page": src, "origin": origin, "pages": per_page}


def annotate(page: dict) -> np.ndarray:
    """Dessine, sur l'image redressée, les lignes d'où vient chaque champ retenu."""
    img = cv2.cvtColor(page["gray"], cv2.COLOR_GRAY2BGR)
    for l in page["docs"]["tesseract"]["lines"]:
        x0, y0, x1, y1 = map(int, l["box"])
        cv2.rectangle(img, (x0, y0), (x1, y1), (190, 190, 190), 1)
    for field, boxes in page["marks"].items():
        r, g, b = COLORS[field]
        for x0, y0, x1, y1 in (map(int, bx) for bx in boxes):
            cv2.rectangle(img, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (b, g, r), 2)
            cv2.putText(img, field, (x0, max(10, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (b, g, r), 1)
    return img


def extract_file(path: str | Path) -> dict:
    pages = [process_page(p) for p in load_pages(path)]
    return merge_pages(pages)


def extract_bytes(data: bytes, filename: str) -> tuple[dict, list[dict]]:
    pages = [process_page(p) for p in load_pages_from_bytes(data, filename)]
    return merge_pages(pages), pages


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p)
        print(json.dumps(extract_file(p), indent=2, ensure_ascii=False))
