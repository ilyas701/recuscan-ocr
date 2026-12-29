"""Expérience : quel prétraitement + quel mode Tesseract donnent le meilleur OCR ?

Mesures sur un échantillon de reçus d'entraînement :
  - sim_texte : similarité caractère par caractère entre le texte OCR et le texte annoté ;
  - recall_<champ> : part des valeurs cibles retrouvées (presque) telles quelles dans le texte OCR.
    C'est la limite haute de ce que l'extracteur pourra trouver ensuite.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import pandas as pd
from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import DATA, FIELDS, RESULTS, load_label, norm, split_keys  # noqa: E402
from src.ocr import gt_doc, tesseract_doc  # noqa: E402

# (mode de prétraitement, psm Tesseract, rotation artificielle en degrés)
CONFIGS = [("raw", 6, 0), ("gray", 6, 0), ("gray_deskew", 6, 0), ("gray_up15", 6, 0), ("gray_up", 6, 0),
           ("binary_up", 6, 0), ("gray", 4, 0),
           # robustesse : mêmes reçus tournés de +/-4 degrés (photo prise de travers)
           ("gray", 6, 4), ("gray_deskew", 6, 4)]


def run(args):
    key, mode, psm, rot = args
    img = cv2.imread(str(DATA / "img" / f"{key}.jpg"))
    if rot:
        h, w = img.shape[:2]
        sign = 1 if int(key) % 2 else -1
        M = cv2.getRotationMatrix2D((w / 2, h / 2), sign * rot, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))
    doc = tesseract_doc(img, mode, psm)
    ocr = norm(" ".join(l["text"] for l in doc["lines"]))
    gt = gt_doc(str(DATA / "box" / f"{key}.csv"), 1, 1)
    ref = norm(" ".join(l["text"] for l in gt["lines"]))
    lab = load_label(key)
    row = {"key": key, "config": f"{mode}/psm{psm}" + (f"/rot{rot}" if rot else ""), "sim_texte": fuzz.ratio(ocr, ref) / 100}
    for f in FIELDS:
        row[f"recall_{f}"] = float(fuzz.partial_ratio(norm(lab[f]), ocr) >= 90)
    return row


if __name__ == "__main__":
    train, _ = split_keys()
    sample = train[::5][:80]
    jobs = [(k, m, p, r) for m, p, r in CONFIGS for k in sample]
    with Pool(2) as pool:
        rows = pool.map(run, jobs)
    df = pd.DataFrame(rows)
    res = df.drop(columns="key").groupby("config", sort=False).mean().round(3)
    print(res.to_string())
    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / "pretraitement_comparaison.csv")
