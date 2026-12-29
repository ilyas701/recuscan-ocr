"""Lance l'OCR (Tesseract, prétraitement retenu) sur les 626 reçus et met le résultat en cache.
Crée aussi la version « OCR parfait » à partir des boîtes annotées de SROIE."""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import CACHE, DATA, all_keys  # noqa: E402
from src.ocr import gt_doc, tesseract_doc  # noqa: E402


def run(key):
    out_t = CACHE / "tesseract" / f"{key}.json"
    out_g = CACHE / "gt" / f"{key}.json"
    img = cv2.imread(str(DATA / "img" / f"{key}.jpg"))
    h, w = img.shape[:2]
    if not out_t.exists():
        out_t.write_text(json.dumps(tesseract_doc(img)))
    if not out_g.exists():
        out_g.write_text(json.dumps(gt_doc(str(DATA / "box" / f"{key}.csv"), w, h)))
    return key


if __name__ == "__main__":
    (CACHE / "tesseract").mkdir(parents=True, exist_ok=True)
    (CACHE / "gt").mkdir(parents=True, exist_ok=True)
    keys = all_keys()
    with Pool(2) as pool:
        for i, _ in enumerate(pool.imap_unordered(run, keys), 1):
            if i % 100 == 0:
                print(f"{i}/{len(keys)}", flush=True)
    print("OK")
