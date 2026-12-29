"""Phase 2b - Extraction de caractéristiques (feature extraction).

À partir de l'image et des lignes OCR, on construit des vecteurs numériques :

1. LIGNES (pour trouver l'entreprise et l'adresse) - une ligne = un vecteur :
   - position / mise en page : y, x, largeur, rang de la ligne...
   - visuel : taille des caractères, densité d'encre (gras), confiance OCR
   - texte : proportions lettres/chiffres, mots-clés, code postal, téléphone...
   - contexte : les mêmes indices pour les lignes voisines

2. CANDIDATS MONTANT (pour le total) - chaque montant trouvé dans le reçu est un candidat :
   - sa valeur, son rang parmi les montants, nb d'occurrences, = espèces - monnaie rendue ?
   - les mots de sa ligne (TOTAL, ROUND, GST, CASH, CHANGE...) et de la ligne précédente
   - sa position dans le reçu

3. CANDIDATS DATE (pour la date) - chaque motif de date trouvé est un candidat.
"""
from __future__ import annotations

import re

import cv2
import numpy as np

from .rules import (ADDRESS_KW, AMOUNT_RE, COMPANY_KW, DATE_PATTERNS, NEG_TOTAL_KW, PHONE_RE,
                    POSTCODE_RE, ROUND_KW, STOP_KW, TOTAL_KW, count_any, digit_ratio, find_dates,
                    has_any, letter_ratio, upper_ratio)

# ---------------------------------------------------------------- visuel


def add_visual_features(doc: dict, gray: np.ndarray | None) -> dict:
    """Ajoute à chaque ligne la densité d'encre et le contraste mesurés directement dans l'image.

    densité d'encre = part des pixels sombres dans le rectangle de la ligne :
    un texte en gras ou en gros caractères (souvent le nom du magasin, le TOTAL) en a plus.
    """
    for l in doc["lines"]:
        l.setdefault("ink", 0.0)
        l.setdefault("dark", 0.0)
    if gray is None:
        return doc
    H, W = gray.shape[:2]
    for l in doc["lines"]:
        x0, y0, x1, y1 = [int(round(v)) for v in l["box"]]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, max(x1, x0 + 1)), min(H, max(y1, y0 + 1))
        crop = gray[y0:y1, x0:x1]
        if crop.size < 4:
            continue
        _, bw = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        l["ink"] = float((bw > 0).mean())
        l["dark"] = float(255 - crop.min()) / 255 if crop.size else 0.0
    return doc


# ---------------------------------------------------------------- lignes

LINE_TEXT_FEATS = ["n_char", "n_words", "letter_r", "digit_r", "upper_r", "kw_company", "kw_address",
                   "kw_stop", "has_postcode", "has_phone", "has_date", "has_amount", "n_comma", "ends_comma",
                   "has_paren", "starts_no", "has_reg_no", "has_ampersand"]


def _text_feats(t: str) -> dict:
    T = t.upper()
    return {
        "n_char": len(t),
        "n_words": len(t.split()),
        "letter_r": letter_ratio(t),
        "digit_r": digit_ratio(t),
        "upper_r": upper_ratio(t),
        "kw_company": count_any(t, COMPANY_KW),
        "kw_address": count_any(t, ADDRESS_KW),
        "kw_stop": count_any(t, STOP_KW),
        "has_postcode": float(bool(POSTCODE_RE.search(t))),
        "has_phone": float(bool(PHONE_RE.search(t))),
        "has_date": float(bool(find_dates(t))),
        "has_amount": float(bool(AMOUNT_RE.search(t))),
        "n_comma": t.count(","),
        "ends_comma": float(t.rstrip().endswith(",")),
        "has_paren": float("(" in t),
        "starts_no": float(bool(re.match(r"\s*(NO|LOT|\d)", T))),
        "has_reg_no": float(bool(re.search(r"\d{4,}-[A-Z]\b|\(\d+-?[A-Z]?\)", T))),
        "has_ampersand": float("&" in t),
    }


def line_features(doc: dict) -> list[dict]:
    lines = doc["lines"]
    n = len(lines)
    if n == 0:
        return []
    W, H = max(doc["width"], 1), max(doc["height"], 1)
    ys = [l["box"][1] for l in lines]
    y_min, y_max = min(ys), max(l["box"][3] for l in lines)
    span = max(y_max - y_min, 1)
    med_h = float(np.median([l["char_h"] for l in lines])) or 1.0
    med_ink = float(np.median([l.get("ink", 0) for l in lines])) or 1e-3
    base = [_text_feats(l["text"]) for l in lines]
    first_stop = next((i for i, b in enumerate(base) if b["kw_stop"] or b["has_phone"]), n)
    first_date = next((i for i, b in enumerate(base) if b["has_date"]), n)
    first_comp = next((i for i, b in enumerate(base) if b["kw_company"]), n)
    first_postcode = next((i for i, b in enumerate(base) if b["has_postcode"]), n)

    feats = []
    for i, l in enumerate(lines):
        x0, y0, x1, y1 = l["box"]
        f = dict(base[i])
        f.update({
            "idx": i, "idx_rel": i / n, "n_lines": n,
            "y_rel": (y0 - y_min) / span, "x0_rel": x0 / W, "x1_rel": x1 / W, "w_rel": (x1 - x0) / W,
            "xc_rel": (x0 + x1) / 2 / W, "centered": float(abs((x0 + x1) / 2 / W - 0.5) < 0.1),
            "char_h_rel": l["char_h"] / med_h, "conf": l.get("conf", 100.0) / 100,
            "ink_rel": l.get("ink", 0) / med_ink, "dark": l.get("dark", 0),
            "before_stop": i - first_stop, "before_date": i - first_date,
            "from_company_kw": i - first_comp, "from_postcode": i - first_postcode,
            "is_max_h_top": float(i < max(6, n // 4) and l["char_h"] >= max(x["char_h"] for x in lines[: max(6, n // 4)])),
        })
        for off, name in [(-1, "prev"), (1, "next"), (-2, "prev2"), (2, "next2")]:
            j = i + off
            if 0 <= j < n:
                b = base[j]
                f[f"{name}_exists"] = 1.0
                for k in ["kw_company", "kw_address", "kw_stop", "has_postcode", "has_phone", "letter_r",
                          "digit_r", "has_date", "n_comma", "ends_comma"]:
                    f[f"{name}_{k}"] = b[k]
                f[f"{name}_char_h_rel"] = lines[j]["char_h"] / med_h
                f[f"{name}_gap"] = abs(lines[j]["box"][1] - y0) / med_h
            else:
                f[f"{name}_exists"] = 0.0
        feats.append(f)
    return feats


# ---------------------------------------------------------------- candidats montant

AMOUNT_CAND_RE = re.compile(r"(?:(RM|\$)\s?)?(?<![\d.,])(\d{1,3}(?:,\d{3})+|\d+)\s?[.,]\s?(\d{2})(?![\d])", re.I)
WORDS_TOTAL = ["TOTAL", "ROUND", "SUB", "GST", "TAX", "CASH", "CHANGE", "DISC", "NETT", "AMOUNT", "AMT",
               "PAY", "DUE", "INCL", "EXCL", "QTY", "ITEM", "RM", "SERVICE", "TENDER", "BALANCE", "GRAND"]


def amount_candidates(doc: dict) -> list[dict]:
    lines = doc["lines"]
    n = len(lines)
    cands = []
    for i, l in enumerate(lines):
        t = l["text"]
        ms = list(AMOUNT_CAND_RE.finditer(t))
        for j, m in enumerate(ms):
            whole = m.group(2).replace(",", "")
            value = float(f"{whole}.{m.group(3)}")
            num = f"{whole if ',' not in m.group(2) else m.group(2)}.{m.group(3)}"
            cands.append({"line": i, "pos": j, "n_in_line": len(ms), "value": value, "num": num,
                          "prefix": (m.group(1) or ""), "raw": m.group(0), "char_pos": m.start() / max(len(t), 1)})
    if not cands:
        return []
    values = sorted({c["value"] for c in cands}, reverse=True)
    vmax = values[0] or 1.0
    counts = {}
    for c in cands:
        counts[c["value"]] = counts.get(c["value"], 0) + 1
    # espèces - monnaie rendue = total (souvent)
    cash = [c["value"] for c in cands if has_any(lines[c["line"]]["text"], ["CASH", "TENDER", "PAID", "PAYMENT"])]
    change = [c["value"] for c in cands if has_any(lines[c["line"]]["text"], ["CHANGE", "BALANCE"])]
    diffs = {round(a - b, 2) for a in cash for b in change if a >= b}
    ys = [l["box"][1] for l in lines]
    span = max(max(ys) - min(ys), 1)
    med_h = float(np.median([l["char_h"] for l in lines])) or 1.0
    for c in cands:
        i = c["line"]
        t = lines[i]["text"].upper()
        prev = lines[i - 1]["text"].upper() if i > 0 else ""
        f = {
            "value": c["value"], "log_value": np.log1p(c["value"]), "value_rel_max": c["value"] / vmax,
            "value_rank": values.index(c["value"]), "is_max": float(c["value"] == vmax),
            "count_same": counts[c["value"]], "is_zero": float(c["value"] == 0),
            "eq_cash_minus_change": float(round(c["value"], 2) in diffs),
            "has_prefix": float(bool(c["prefix"])), "pos_in_line": c["pos"], "n_in_line": c["n_in_line"],
            "is_last_in_line": float(c["pos"] == c["n_in_line"] - 1), "char_pos": c["char_pos"],
            "line_idx_rel": i / n, "line_y_rel": (lines[i]["box"][1] - min(ys)) / span,
            "line_char_h_rel": lines[i]["char_h"] / med_h, "line_ink": lines[i].get("ink", 0),
            "x1_rel": lines[i]["box"][2] / max(doc["width"], 1),
            "n_cands": len(cands),
        }
        for w in WORDS_TOTAL:
            f[f"kw_{w}"] = float(w in t)
            f[f"prev_kw_{w}"] = float(w in prev)
        f["kw_total_round"] = float("TOTAL" in t and "ROUND" in t)
        f["kw_total_only"] = float("TOTAL" in t and not has_any(t, NEG_TOTAL_KW))
        c["feats"] = f
    return cands


# ---------------------------------------------------------------- candidats date


def date_candidates(doc: dict) -> list[dict]:
    lines = doc["lines"]
    n = max(len(lines), 1)
    cands = []
    for i, l in enumerate(lines):
        for m in re.finditer("|".join(f"(?:{p})" for p in DATE_PATTERNS), l["text"], re.I):
            cands.append({"line": i, "raw": m.group(0)})
    for k, c in enumerate(cands):
        t = lines[c["line"]]["text"].upper()
        raw = c["raw"]
        years = re.findall(r"(?:19|20)\d{2}", raw)
        f = {
            "cand_rank": k, "n_cands": len(cands), "line_idx_rel": c["line"] / n,
            "kw_date": float("DATE" in t), "kw_time": float(bool(re.search(r"\d{1,2}:\d{2}", t))),
            "kw_neg": float(has_any(t, ["EXP", "DUE", "VALID", "BIRTH", "PRINT"])),
            "has_slash": float("/" in raw), "has_dash": float("-" in raw), "has_month_name": float(bool(re.search("[A-Z]", raw.upper()))),
            "len": len(raw), "year4": float(bool(years)),
            "year_ok": float(any(2014 <= int(y) <= 2020 for y in years)) if years else 0.5,
        }
        for p_i, p in enumerate(DATE_PATTERNS):
            f[f"pat_{p_i}"] = float(bool(re.fullmatch(p, raw, re.I)))
        c["feats"] = f
    return cands
