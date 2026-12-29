"""Expérience : EasyOCR à la place de Tesseract, et fusion des deux OCR.

Sur les 126 reçus de test (même split que partout) :
  - plafond : part des reçus où la vraie valeur apparaît sans faute dans le texte OCR ;
  - F1 du modèle (LightGBM entraîné sur Tesseract + OCR annoté) appliqué au texte EasyOCR ;
  - + base de fournisseurs connus (construite sur les réponses d'entraînement uniquement) ;
  - fusion : on extrait avec les deux OCR ; pour chaque champ, on garde la valeur qui correspond
    à un fournisseur connu, sinon celle dont le modèle est le plus sûr.
"""
import json
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import CACHE, DATA, MODELS, RESULTS, load_label, norm, split_keys  # noqa: E402
from src.evaluate import per_document, score  # noqa: E402
from src.features import add_visual_features  # noqa: E402
from src.known_merchants import KnownMerchants  # noqa: E402
from src.fusion import fuse  # noqa: E402
from src.model import ReceiptExtractor  # noqa: E402
from src.preprocess import preprocess  # noqa: E402

FIELDS = ["company", "date", "address", "total"]


def load_easy(k):
    vis = CACHE / "easyocr_vis" / f"{k}.json"
    if vis.exists():
        return json.loads(vis.read_text())
    doc = json.loads((CACHE / "easyocr" / f"{k}.json").read_text())
    doc = add_visual_features(doc, preprocess(cv2.imread(str(DATA / "img" / f"{k}.jpg")))[0])
    vis.parent.mkdir(exist_ok=True)
    vis.write_text(json.dumps(doc))
    return doc


def presence(docs, keys, labels):
    out = {}
    for f in ["company", "address"]:
        ok = sum(labels[k][f].upper().replace(" ", "") in
                 "".join(l["text"] for l in docs[k]["lines"]).upper().replace(" ", "") for k in keys)
        out[f] = round(ok / len(keys), 3)
    return out


def predict_full(model, doc):
    """Prédiction + confiance par champ."""
    out, det = model.predict(doc, return_details=True)
    return out, det["confidence"]


if __name__ == "__main__":
    train, test = split_keys()
    labels = {k: load_label(k) for k in train + test}
    seen = {norm(labels[k]["company"]) for k in train}
    known = [k for k in test if norm(labels[k]["company"]) in seen]
    new = [k for k in test if k not in set(known)]

    model = ReceiptExtractor.load(MODELS / "extractor.pkl")
    km = KnownMerchants().fit([labels[k] for k in train])
    tess = {k: json.loads((CACHE / "tesseract_vis" / f"{k}.json").read_text()) for k in test}
    easy = {k: load_easy(k) for k in test}

    print("Plafond Tesseract :", presence(tess, test, labels))
    print("Plafond EasyOCR   :", presence(easy, test, labels))

    P = {"tesseract": {k: predict_full(model, tess[k]) for k in test},
         "easyocr": {k: predict_full(model, easy[k]) for k in test}}

    rows = []

    def add(name, preds):
        f1 = score(preds, test)["f1"]
        rows.append({"methode": name, **f1.to_dict(),
                     "moyenne_magasins_connus": score({k: preds[k] for k in known}, known)["f1"]["moyenne"],
                     "moyenne_magasins_nouveaux": score({k: preds[k] for k in new}, new)["f1"]["moyenne"]})

    for o in ["tesseract", "easyocr"]:
        raw = {k: P[o][k][0] for k in test}
        add(f"{o}", raw)
        add(f"{o} + fournisseurs connus", {k: km.normalize(raw[k])[0] for k in test})

    # fusion des deux OCR (même règle que l'application : src/fusion.py)
    fused = {k: fuse({"tesseract": P["tesseract"][k], "easyocr": P["easyocr"][k]}, km)[0] for k in test}
    add("fusion Tesseract + EasyOCR + fournisseurs connus", fused)

    res = pd.DataFrame(rows).round(3)
    print(res.to_string(index=False))
    res.to_csv(RESULTS / "easyocr_scores.csv", index=False)
    km.save(MODELS / "known_merchants.json")

    # scores du modèle final (format identique aux autres méthodes, pour make_report.py)
    final_gt = {k: km.normalize(model.predict(json.loads((CACHE / "gt_vis" / f"{k}.json").read_text())))[0] for k in test}
    for o, preds in [("gt", final_gt), ("tesseract", fused)]:
        score(preds, test).to_csv(RESULTS / f"scores_complet_{o}.csv")
        per_document(preds, test).to_csv(RESULTS / f"erreurs_par_document_complet_{o}.csv", index=False)
        (RESULTS / f"preds_complet_{o}.json").write_text(json.dumps(preds, indent=1, ensure_ascii=False))
