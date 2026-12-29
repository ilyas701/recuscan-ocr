"""Phase 2a - OCR : transforme une image en une liste de lignes de texte avec leurs positions.

Deux sources produisent exactement le même format :
  - tesseract_doc() : notre OCR (Tesseract) utilisé dans l'application ;
  - gt_doc()        : les boîtes annotées de SROIE (OCR « parfait »), pour évaluer
                      l'extracteur indépendamment des erreurs d'OCR.

Format d'un document :
  {"width": W, "height": H, "lines": [
      {"text": "TOTAL 9.00", "box": [x0, y0, x1, y1], "conf": 91.0, "char_h": 14.2}, ...]}
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytesseract

from .preprocess import preprocess

TESS_CONFIG = "--oem 1 --psm 6"


def tesseract_doc(img: np.ndarray, mode: str = "gray_deskew", psm: int = 6, pre: tuple | None = None) -> dict:
    """pre : résultat de preprocess() déjà calculé (évite de le refaire)."""
    proc, info = pre if pre is not None else preprocess(img, mode)
    s = info["scale"]
    df = pytesseract.image_to_data(
        proc, config=f"--oem 1 --psm {psm}", output_type=pytesseract.Output.DATAFRAME
    )
    df = df[(df.conf > -1) & df.text.notna()]
    df = df[df.text.astype(str).str.strip() != ""]
    lines = []
    for _, g in df.groupby(["block_num", "par_num", "line_num"], sort=False):
        g = g.sort_values("left")
        x0, y0 = g.left.min() / s, g.top.min() / s
        x1, y1 = (g.left + g.width).max() / s, (g.top + g.height).max() / s
        lines.append(
            {
                "text": " ".join(g.text.astype(str)),
                "box": [float(x0), float(y0), float(x1), float(y1)],
                "conf": float(g.conf.mean()),
                "char_h": float(np.median(g.height) / s),
            }
        )
    lines.sort(key=lambda l: (l["box"][1] + l["box"][3]) / 2)
    h, w = img.shape[:2]
    return {"width": w, "height": h, "lines": lines, "angle": info["angle"]}


def tesseract_text(img: np.ndarray, mode: str = "gray_deskew", psm: int = 6) -> str:
    proc, _ = preprocess(img, mode)
    return pytesseract.image_to_string(proc, config=f"--oem 1 --psm {psm}")


def _read_gt_boxes(csv_path: str) -> list[dict]:
    boxes = []
    with open(csv_path, encoding="utf-8", errors="ignore") as f:
        for raw in f:
            parts = raw.strip().split(",", 8)
            if len(parts) < 9:
                continue
            xs = [int(parts[i]) for i in (0, 2, 4, 6)]
            ys = [int(parts[i]) for i in (1, 3, 5, 7)]
            boxes.append({"text": parts[8], "box": [min(xs), min(ys), max(xs), max(ys)]})
    return boxes


def group_into_lines(boxes: list[dict]) -> list[dict]:
    """Regroupe des boîtes de mots/segments en lignes (chevauchement vertical > 50 %)."""
    boxes = sorted(boxes, key=lambda b: (b["box"][1] + b["box"][3]) / 2)
    lines: list[list[dict]] = []
    for b in boxes:
        cy = (b["box"][1] + b["box"][3]) / 2
        if lines:
            last = lines[-1]
            ly0 = np.mean([x["box"][1] for x in last])
            ly1 = np.mean([x["box"][3] for x in last])
            lcy = (ly0 + ly1) / 2
            if ly0 < cy < ly1 and b["box"][1] < lcy < b["box"][3]:
                last.append(b)
                continue
        lines.append([b])
    out = []
    for group in lines:
        group.sort(key=lambda b: b["box"][0])
        x0 = min(b["box"][0] for b in group)
        y0 = min(b["box"][1] for b in group)
        x1 = max(b["box"][2] for b in group)
        y1 = max(b["box"][3] for b in group)
        out.append(
            {
                "text": " ".join(b["text"] for b in group),
                "box": [x0, y0, x1, y1],
                "conf": 100.0,
                "char_h": float(np.median([b["box"][3] - b["box"][1] for b in group])),
            }
        )
    return out


def gt_doc(csv_path: str, width: int, height: int) -> dict:
    return {"width": width, "height": height, "lines": group_into_lines(_read_gt_boxes(csv_path)), "angle": 0.0}


# ---------------------------------------------------------------- EasyOCR (OCR deep learning)
_EASY = None


def get_easyocr():
    """Charge EasyOCR une seule fois (modèles téléchargés au premier appel, ~100 Mo)."""
    global _EASY
    if _EASY is None:
        import easyocr
        _EASY = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _EASY


def easyocr_doc(img: np.ndarray) -> dict:
    """Même format que tesseract_doc() : lignes avec texte, boîte, confiance et hauteur des caractères."""
    res = get_easyocr().readtext(img, paragraph=False)
    boxes = []
    for pts, text, conf in res:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        boxes.append({"text": text, "box": [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))],
                      "conf": float(conf) * 100})
    lines = group_into_lines(boxes)
    # confiance de la ligne = moyenne des segments qui la composent
    for l in lines:
        segs = [b for b in boxes if b["box"][0] >= l["box"][0] - 1 and b["box"][2] <= l["box"][2] + 1
                and b["box"][1] >= l["box"][1] - 1 and b["box"][3] <= l["box"][3] + 1]
        l["conf"] = float(np.mean([b["conf"] for b in segs])) if segs else 50.0
    h, w = img.shape[:2]
    return {"width": w, "height": h, "lines": lines, "angle": 0.0}
