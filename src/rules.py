"""Motifs regex (dates, montants, mots-clés).

Utilisés de deux façons :
  1. directement par la baseline « règles » (piste du cahier des charges) ;
  2. comme *features* pour le modèle entraîné (le modèle apprend quand leur faire confiance).
"""
from __future__ import annotations

import re

MONTHS = r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)[A-Z]*"
DATE_PATTERNS = [
    r"\b\d{1,2}[/\-.]\d{1,2}[/\-.](?:\d{4}|\d{2})\b",          # 25/12/2018, 25-12-18
    r"\b\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}\b",                     # 2018-12-25
    rf"\b\d{{1,2}}[ \-/]?{MONTHS}[ \-/,]*(?:\d{{4}}|\d{{2}})\b",  # 25 DEC 2018, 25-DEC-18
    rf"\b{MONTHS} \d{{1,2}},? \d{{4}}\b",                       # DEC 25, 2018
    r"\b(?:0[1-9]|[12]\d|3[01])(?:0[1-9]|1[0-2])20\d{2}\b",        # 25122018 (jjmmaaaa plausible)
    r"\b20\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\b",        # 20181225
]
DATE_RE = re.compile("|".join(f"(?:{p})" for p in DATE_PATTERNS), re.IGNORECASE)
AMOUNT_RE = re.compile(r"(?<![\d.])(?:RM\s*)?(\d{1,3}(?:,\d{3})*|\d+)[.,](\d{2})(?![\d])")
POSTCODE_RE = re.compile(r"\b\d{5}\b")
PHONE_RE = re.compile(r"\b0\d{1,2}[- ]?\d{3,4}[- ]?\d{3,4}\b")

COMPANY_KW = ["SDN", "BHD", "BERHAD", "ENTERPRISE", "TRADING", "RESTAURANT", "RESTORAN", "STORE",
              "MART", "HARDWARE", "SHOP", "S/B", "PLT", "CO.", "COMPANY", "MARKETING", "STATIONERY",
              "BOOK", "BAKERY", "CAFE", "KEDAI", "SYARIKAT", "PERNIAGAAN", "HOLDINGS", "INDUSTRIES"]
ADDRESS_KW = ["JALAN", "JLN", "TAMAN", "NO.", "NO ", "LOT", "LORONG", "BLOK", "BLOCK", "KAMPUNG",
              "KG", "PERSIARAN", "BANDAR", "KUALA", "LUMPUR", "SELANGOR", "JOHOR", "BAHRU", "PETALING",
              "JAYA", "SHAH ALAM", "KLANG", "PUCHONG", "CHERAS", "MALAYSIA", "PENANG", "PERAK", "MELAKA",
              "SUBANG", "SEKSYEN", "BATU", "FLOOR", "TINGKAT", "INDUSTRIAL", "PUSAT", "WILAYAH"]
STOP_KW = ["TEL", "FAX", "GST", "REG", "INVOICE", "RECEIPT", "DATE", "CASHIER", "TAX", "BILL", "PHONE",
           "EMAIL", "WWW", "DOC", "NO:"]
TOTAL_KW = ["TOTAL", "AMOUNT", "AMT", "NETT", "NET", "PAYABLE", "GRAND", "DUE", "BALANCE"]
NEG_TOTAL_KW = ["SUB", "GST", "TAX", "DISC", "CHANGE", "CASH", "TENDER", "QTY", "ITEM", "SAVING",
                "EXCL", "ROUNDING ADJ", "SERVICE", "CHARGE", "POINT", "PAID", "VISA", "CARD"]
ROUND_KW = ["ROUND", "RND"]


def has_any(text: str, kws: list[str]) -> bool:
    t = text.upper()
    return any(k in t for k in kws)


def count_any(text: str, kws: list[str]) -> int:
    t = text.upper()
    return sum(k in t for k in kws)


def find_dates(text: str) -> list[str]:
    return [m.group(0) for m in DATE_RE.finditer(text)]


def find_amounts(text: str) -> list[tuple[str, float]]:
    """Montants de la forme 12.50 / 1,234.00 / RM 9.00. Renvoie (texte normalisé, valeur)."""
    out = []
    for m in AMOUNT_RE.finditer(text):
        whole = m.group(1).replace(",", "")
        s = f"{whole}.{m.group(2)}"
        try:
            out.append((s, float(s)))
        except ValueError:
            pass
    return out


def letter_ratio(text: str) -> float:
    t = text.replace(" ", "")
    return sum(c.isalpha() for c in t) / max(len(t), 1)


def digit_ratio(text: str) -> float:
    t = text.replace(" ", "")
    return sum(c.isdigit() for c in t) / max(len(t), 1)


def upper_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(c.isupper() for c in letters) / max(len(letters), 1)


REG_NO_RE = re.compile(r"\s*[\(\[]?\s*(?:CO\.?\s*(?:REG\.?)?\s*(?:NO\.?)?\s*:?\s*)?\d{4,}\s*-\s*[A-Z]\s*[\)\]]?.*$", re.I)


def clean_company(text: str) -> str:
    """Retire le numéro d'immatriculation collé au nom (ex. « (519537-X) »).
    Convention observée dans les annotations : il n'est jamais inclus dans le nom de l'entreprise."""
    return REG_NO_RE.sub("", text).strip(" ,.-") if REG_NO_RE.search(text) else text.strip()
