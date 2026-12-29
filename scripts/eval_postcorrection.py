"""Expérience : la post-correction de l'OCR améliore-t-elle les scores bout en bout (Tesseract) ?

Protocole honnête (aucune fuite du test) :
  - reçus de TEST : corrigés avec un lexique construit sur les 500 reçus d'entraînement ;
  - reçus d'ENTRAÎNEMENT : chacun est corrigé avec un lexique construit sur les 4 autres plis
    (5 plis), pour qu'aucun reçu ne soit corrigé avec son propre texte annoté ;
  - même modèle (LightGBM, train Tesseract + OCR annoté) réentraîné sur le texte corrigé.
Trois variantes comparées : sans correction / mots seulement / mots + lignes connues.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import CACHE, MODELS, RESULTS, load_label, norm, split_keys  # noqa: E402
from src.evaluate import per_document, score  # noqa: E402
from src.model import ReceiptExtractor  # noqa: E402
from src.postcorrect import OcrCorrector  # noqa: E402


def load(src, keys):
    return {k: json.loads((CACHE / f"{src}_vis" / f"{k}.json").read_text()) for k in keys}


def exact_presence(docs, keys, labels):
    """Plafond : part des reçus où la vraie valeur apparaît SANS faute dans le texte OCR."""
    out = {}
    for f in ["company", "address"]:
        ok = 0
        for k in keys:
            full = "".join(l["text"] for l in docs[k]["lines"]).upper().replace(" ", "")
            ok += labels[k][f].upper().replace(" ", "") in full
        out[f] = round(ok / len(keys), 3)
    return out


def corrected_set(variant, tess, gt, labels, train, test):
    words, lines, cut = VARIANTS[variant]
    out = {}
    rng = np.random.RandomState(0)
    tr = np.array(train)
    rng.shuffle(tr)
    for fold in np.array_split(tr, 5):
        others = [k for k in train if k not in set(fold)]
        c = OcrCorrector(words, lines, cut).fit([gt[k] for k in others], [labels[k] for k in others])
        out.update({k: c.correct(tess[k]) for k in fold})
    full = OcrCorrector(words, lines, cut).fit([gt[k] for k in train], [labels[k] for k in train])
    out.update({k: full.correct(tess[k]) for k in test})
    return out, full


# variante : (correction des mots, correction des lignes, seuil de ressemblance des lignes)
VARIANTS = {"mots": (True, False, 90), "mots + lignes": (True, True, 90),
            "lignes (seuil 90)": (False, True, 90), "lignes (seuil 95)": (False, True, 95)}


def split_known(keys_test, train, labels):
    seen = {norm(labels[k]["company"]) for k in train}
    return [k for k in keys_test if norm(labels[k]["company"]) in seen]


if __name__ == "__main__":
    train, test = split_keys()
    keys = train + test
    labels = {k: load_label(k) for k in keys}
    tess, gt = load("tesseract", keys), load("gt", keys)

    rows, plafonds, store = [], [], {}
    known = split_known(test, train, labels)
    unknown = [k for k in test if k not in set(known)]
    print(f"magasins déjà vus : {len(known)} / {len(test)}")
    for variant in ["sans correction", *VARIANTS]:
        if variant == "sans correction":
            docs, corr = tess, None
        else:
            docs, corr = corrected_set(variant, tess, gt, labels, train, test)
        plafonds.append({"variante": variant, **exact_presence(docs, test, labels)})
        m = ReceiptExtractor().fit({**{f"t_{k}": docs[k] for k in train}, **{f"g_{k}": gt[k] for k in train}},
                                   {**{f"t_{k}": labels[k] for k in train}, **{f"g_{k}": labels[k] for k in train}})
        preds = {k: m.predict(docs[k]) for k in test}
        df = score(preds, test)
        rows.append({"variante": variant, **df["f1"].to_dict(),
                     "moyenne_magasins_connus": score({k: preds[k] for k in known}, known)["f1"]["moyenne"],
                     "moyenne_magasins_nouveaux": score({k: preds[k] for k in unknown}, unknown)["f1"]["moyenne"]})
        store[variant] = (m, corr, preds, df)
        print(f"== {variant}\n{df}\n", flush=True)

    res = pd.DataFrame(rows).round(3)
    pla = pd.DataFrame(plafonds)
    print(res.to_string(index=False))
    print("\nPlafond (valeur lue sans faute) :\n", pla.to_string(index=False))
    res.to_csv(RESULTS / "postcorrection_scores.csv", index=False)
    pla.to_csv(RESULTS / "postcorrection_plafond.csv", index=False)

    # sauvegarde de la meilleure variante (pour l'application)
    best = res.sort_values("moyenne", ascending=False).iloc[0]["variante"]
    m, corr, preds, df = store[best]
    print("\nMeilleure variante :", best)
    if corr is not None:
        corr.save(MODELS / "ocr_corrector.json")
        m.save(MODELS / "extractor_postcorrection.pkl")
        df.to_csv(RESULTS / "scores_postcorr_tesseract.csv")
        per_document(preds, test).to_csv(RESULTS / "erreurs_par_document_postcorr_tesseract.csv", index=False)
        (RESULTS / "preds_postcorr_tesseract.json").write_text(json.dumps(preds, indent=1, ensure_ascii=False))
