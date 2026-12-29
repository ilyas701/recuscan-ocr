"""Baseline « règles » : la piste du cahier des charges (Tesseract + expressions régulières).

Aucun apprentissage : des règles écrites à la main. Sert de point de comparaison.
"""
from __future__ import annotations

from .rules import (ADDRESS_KW, COMPANY_KW, NEG_TOTAL_KW, PHONE_RE, POSTCODE_RE, ROUND_KW, STOP_KW,
                    TOTAL_KW, clean_company, find_amounts, find_dates, has_any, letter_ratio)


def extract_regex(doc: dict) -> dict:
    lines = [l["text"].strip() for l in doc["lines"] if l["text"].strip()]
    out = {"company": "", "date": "", "address": "", "total": ""}

    # Date : de préférence sur une ligne contenant « DATE », sinon le premier motif trouvé
    dated = [(("DATE" in t.upper()), i, d[0]) for i, t in enumerate(lines) for d in [find_dates(t)] if d]
    if dated:
        out["date"] = sorted(dated, key=lambda x: (not x[0], x[1]))[0][2]

    # Total : priorité au « total arrondi », puis à une ligne TOTAL sans mot négatif, sinon le plus grand montant
    best = None
    for t in lines:
        am = [a for a in find_amounts(t) if a[1] > 0]
        if not am or not has_any(t, TOTAL_KW):
            continue
        prio = 2 if has_any(t, ROUND_KW) else (1 if not has_any(t, NEG_TOTAL_KW) else 0)
        cand = (prio, am[-1][1], am[-1][0])
        if best is None or cand[:2] > best[:2]:
            best = cand
    if best:
        out["total"] = best[2]
    else:
        allam = [a for t in lines for a in find_amounts(t)]
        if allam:
            out["total"] = max(allam, key=lambda a: a[1])[0]

    # Entreprise : première ligne (dans le haut du reçu) avec un mot-clé d'entreprise,
    # sinon la première ligne « lisible » (majoritairement des lettres)
    top = lines[: max(8, len(lines) // 3)]
    comp_idx = next((i for i, t in enumerate(top) if has_any(t, COMPANY_KW)), None)
    if comp_idx is None:
        comp_idx = next((i for i, t in enumerate(top) if len(t) >= 5 and letter_ratio(t) > 0.7), None)
    if comp_idx is not None:
        out["company"] = clean_company(top[comp_idx])

    # Adresse : lignes consécutives après l'entreprise contenant des mots d'adresse ou un code postal,
    # jusqu'à une ligne de type TEL / GST / DATE
    start = (comp_idx or 0) + 1
    addr = []
    for t in lines[start: start + 8]:
        if has_any(t, STOP_KW) or PHONE_RE.search(t):
            if addr:
                break
            continue
        if has_any(t, ADDRESS_KW) or POSTCODE_RE.search(t) or (addr and letter_ratio(t) > 0.6):
            addr.append(t)
        elif addr:
            break
    out["address"] = " ".join(addr)
    return out
