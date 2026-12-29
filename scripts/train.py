"""Entraîne le modèle, l'évalue sur le jeu de test et sauvegarde le modèle final.

Étapes :
  1. charge les documents OCR (cache) et ajoute les features visuelles mesurées dans l'image ;
  2. compare deux jeux d'entraînement : Tesseract seul / Tesseract + OCR annoté (augmentation) ;
  3. validation croisée 5 plis sur le train (stabilité des scores) ;
  4. ablation : contribution des features visuelles et de contexte ;
  5. sauvegarde models/extractor.pkl (utilisé par l'application).
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import CACHE, DATA, MODELS, RESULTS, all_keys, load_label, split_keys  # noqa: E402
from src.evaluate import per_document, score  # noqa: E402
from src.features import add_visual_features  # noqa: E402
from src.model import ReceiptExtractor  # noqa: E402
from src.preprocess import preprocess, to_gray  # noqa: E402


def load_doc(args):
    key, src = args
    out = CACHE / f"{src}_vis" / f"{key}.json"
    if out.exists():
        return key, json.loads(out.read_text())
    doc = json.loads((CACHE / src / f"{key}.json").read_text())
    img = cv2.imread(str(DATA / "img" / f"{key}.jpg"))
    gray = preprocess(img)[0] if src == "tesseract" else to_gray(img)  # même repère que les boîtes
    doc = add_visual_features(doc, gray)
    out.write_text(json.dumps(doc))
    return key, doc


def load_docs(keys, src):
    (CACHE / f"{src}_vis").mkdir(exist_ok=True)
    with Pool(2) as p:
        return dict(p.map(load_doc, [(k, src) for k in keys]))


def drop_features(docs, kind):
    """Pour l'ablation : neutralise un groupe de features."""
    out = {}
    for k, d in docs.items():
        d = json.loads(json.dumps(d))
        for l in d["lines"]:
            if kind == "visual":
                l["ink"], l["dark"], l["char_h"], l["conf"] = 0.0, 0.0, 10.0, 100.0
        out[k] = d
    return out


def evaluate(model, docs, keys):
    preds = {k: model.predict(docs[k]) for k in keys}
    return score(preds, keys), preds


if __name__ == "__main__":
    train, test = split_keys()
    keys = all_keys()
    tess = load_docs(keys, "tesseract")
    gt = load_docs(keys, "gt")
    labels = {k: load_label(k) for k in keys}
    print(f"train={len(train)}  test={len(test)}")

    summary = []

    def run(name, train_docs, train_labels):
        m = ReceiptExtractor().fit(train_docs, train_labels)
        for src, docs in [("gt", gt), ("tesseract", tess)]:
            df, preds = evaluate(m, docs, test)
            summary.append({"modele": name, "ocr_test": src, **df["f1"].to_dict()})
            print(f"== {name} | OCR test = {src}\n{df}\n", flush=True)
        return m

    # 2. jeux d'entraînement
    m_t = run("LightGBM (train Tesseract)", {k: tess[k] for k in train}, labels)
    aug_docs = {**{f"t_{k}": tess[k] for k in train}, **{f"g_{k}": gt[k] for k in train}}
    aug_labels = {**{f"t_{k}": labels[k] for k in train}, **{f"g_{k}": labels[k] for k in train}}
    m_aug = run("LightGBM (train Tesseract + OCR annoté)", aug_docs, aug_labels)

    # 4. ablation sur la meilleure configuration (sur test Tesseract)
    tess_novis = drop_features(tess, "visual")
    gt_novis = drop_features(gt, "visual")
    m_nv = ReceiptExtractor().fit({**{f"t_{k}": tess_novis[k] for k in train}, **{f"g_{k}": gt_novis[k] for k in train}}, aug_labels)
    for src, docs in [("gt", gt_novis), ("tesseract", tess_novis)]:
        df, _ = evaluate(m_nv, docs, test)
        summary.append({"modele": "Ablation : sans features visuelles", "ocr_test": src, **df["f1"].to_dict()})

    # 3. validation croisée 5 plis (sur le train uniquement, test Tesseract de chaque pli)
    rng = np.random.RandomState(0)
    tr = np.array(train)
    rng.shuffle(tr)
    folds = np.array_split(tr, 5)
    cv = []
    for i in range(5):
        val = list(folds[i])
        fit_keys = [k for k in train if k not in set(val)]
        m = ReceiptExtractor().fit({**{f"t_{k}": tess[k] for k in fit_keys}, **{f"g_{k}": gt[k] for k in fit_keys}},
                                   {**{f"t_{k}": labels[k] for k in fit_keys}, **{f"g_{k}": labels[k] for k in fit_keys}})
        df, _ = evaluate(m, tess, val)
        cv.append(df["f1"])
    cv = pd.DataFrame(cv)
    cv_res = pd.DataFrame({"moyenne": cv.mean(), "ecart_type": cv.std()}).round(3)
    print("== Validation croisée 5 plis (F1, OCR Tesseract)\n", cv_res, "\n")
    cv_res.to_csv(RESULTS / "cv_5plis.csv")

    # résumé + sauvegarde
    summ = pd.DataFrame(summary).round(3)
    summ.to_csv(RESULTS / "scores_lightgbm.csv", index=False)
    print(summ.to_string(index=False))

    final = m_aug
    MODELS.mkdir(exist_ok=True)
    final.save(MODELS / "extractor.pkl")
    for src, docs in [("gt", gt), ("tesseract", tess)]:
        df, preds = evaluate(final, docs, test)
        df.to_csv(RESULTS / f"scores_final_{src}.csv")
        per_document(preds, test).to_csv(RESULTS / f"erreurs_par_document_{src}.csv", index=False)
        (RESULTS / f"preds_final_{src}.json").write_text(json.dumps(preds, indent=1, ensure_ascii=False))
    for name in ["line", "amount", "date"]:
        final.feature_importance(name).round(1).to_csv(RESULTS / f"importance_{name}.csv")
        print(f"\nTop features ({name}):\n", final.feature_importance(name, 8).round(0))
