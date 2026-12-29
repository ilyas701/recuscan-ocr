"""Lance EasyOCR (OCR à base de deep learning : détecteur CRAFT + reconnaissance CRNN)
sur des reçus (image en gris + redressée, comme pour Tesseract) et met le résultat en cache dans data/cache/easyocr, au même format que Tesseract.

    python scripts/run_easyocr.py test      # les 126 reçus de test
    python scripts/run_easyocr.py train     # les 500 reçus d'entraînement
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import CACHE, DATA, split_keys  # noqa: E402
from src.ocr import easyocr_doc, get_easyocr  # noqa: E402
from src.preprocess import preprocess  # noqa: E402

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "test"
    train, test = split_keys()
    keys = {"test": test, "train": train, "all": train + test}[which]
    out_dir = CACHE / "easyocr"
    out_dir.mkdir(parents=True, exist_ok=True)
    get_easyocr()
    t0 = time.time()
    for i, k in enumerate(keys):
        out = out_dir / f"{k}.json"
        if out.exists():
            continue
        img = cv2.imread(str(DATA / "img" / f"{k}.jpg"))
        gray = preprocess(img)[0]  # même image que Tesseract : gris + redressée
        out.write_text(json.dumps(easyocr_doc(gray)))
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(keys)}  {time.time() - t0:.0f} s", flush=True)
    print("terminé", flush=True)
