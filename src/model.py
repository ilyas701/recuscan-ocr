"""Phases 3 et 4 - Apprentissage et reconnaissance.

Quatre petits modèles LightGBM (arbres de décision « boostés », rapides sur CPU) :
  - line_model   : classe chaque ligne en  autre / entreprise / adresse
  - amount_model : probabilité qu'un montant candidat soit le TOTAL
  - prefix_model : faut-il garder « RM » / « $ » devant le total (comme écrit sur le reçu) ?
  - date_model   : probabilité qu'un candidat date soit LA date du reçu

Étiquetage automatique des lignes OCR par appariement approximatif (rapidfuzz),
car le texte de Tesseract n'est jamais exactement celui des annotations.
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from .common import norm
from .features import amount_candidates, date_candidates, line_features
from .rules import clean_company

LINE_CLASSES = ["other", "company", "address"]
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=42, verbose=-1, n_jobs=1)


# ------------------------------------------------------------------ étiquetage

def label_lines(doc: dict, label: dict) -> list[int]:
    comp, addr = norm(label["company"]), norm(label["address"])
    out = []
    for l in doc["lines"]:
        t = norm(l["text"])
        y = 0
        if len(t) >= 3 and comp and (
            fuzz.ratio(t, comp) >= 80
            or (fuzz.partial_ratio(t, comp) >= 90 and 0.4 * len(comp) <= len(t) <= 1.3 * len(comp))
        ):
            y = 1
        elif len(t) >= 4 and addr and fuzz.partial_ratio(t, addr) >= 85 and len(t) <= 1.2 * len(addr) + 5:
            y = 2
        out.append(y)
    return out


def total_value(s: str) -> float | None:
    v = re.sub(r"[^\d.]", "", s.replace(",", ""))
    try:
        return float(v)
    except ValueError:
        return None


def has_prefix(s: str) -> bool:
    return bool(re.match(r"\s*(RM|\$)", s, re.I))


# ------------------------------------------------------------------ construction des jeux

def build_tables(docs: dict[str, dict], labels: dict[str, dict]):
    """Transforme les documents en 4 tableaux (features + étiquette + identifiant du reçu)."""
    L, A, P, D = [], [], [], []
    for key, doc in docs.items():
        lab = labels[key]
        for f, y in zip(line_features(doc), label_lines(doc, lab)):
            L.append({**f, "_y": y, "_key": key})
        tv = total_value(lab["total"])
        for c in amount_candidates(doc):
            pos = tv is not None and abs(c["value"] - tv) < 1e-6
            A.append({**c["feats"], "_y": int(pos), "_key": key})
            if pos and c["prefix"]:
                P.append({**c["feats"], "prefix_space": float(" " in c["raw"][:4]),
                          "_y": int(has_prefix(lab["total"])), "_key": key})
        for c in date_candidates(doc):
            D.append({**c["feats"], "_y": int(norm(c["raw"]) == norm(lab["date"])), "_key": key})
    return tuple(pd.DataFrame(x) for x in (L, A, P, D))


def _xy(df: pd.DataFrame, cols: list[str] | None = None):
    X = df.drop(columns=["_y", "_key"])
    if cols is not None:
        X = X.reindex(columns=cols, fill_value=0.0)
    return X.astype(float).fillna(-999), df["_y"].values


# ------------------------------------------------------------------ modèle

class ReceiptExtractor:
    def __init__(self):
        self.models: dict[str, lgb.LGBMClassifier] = {}
        self.cols: dict[str, list[str]] = {}

    # ---------------- entraînement
    def fit(self, docs: dict[str, dict], labels: dict[str, dict]) -> "ReceiptExtractor":
        tables = dict(zip(["line", "amount", "prefix", "date"], build_tables(docs, labels)))
        for name, df in tables.items():
            if df.empty or df["_y"].nunique() < 2:
                continue
            X, y = _xy(df)
            params = dict(LGB_PARAMS)
            if name == "line":
                params.update(objective="multiclass", class_weight="balanced")
            m = lgb.LGBMClassifier(**params)
            m.fit(X, y)
            self.models[name], self.cols[name] = m, list(X.columns)
        return self

    def _proba(self, name: str, rows: list[dict]) -> np.ndarray:
        df = pd.DataFrame(rows).reindex(columns=self.cols[name], fill_value=0.0).astype(float).fillna(-999)
        return self.models[name].predict_proba(df)

    # ---------------- reconnaissance
    def predict(self, doc: dict, return_details: bool = False):
        lines = doc["lines"]
        out = {"company": "", "date": "", "address": "", "total": ""}
        det = {"company_lines": [], "address_lines": [], "total_line": None, "date_line": None, "confidence": {}}

        if lines:
            P = self._proba("line", line_features(doc))  # colonnes : other, company, address
            for cls, field in [(1, "company"), (2, "address")]:
                p = P[:, cls]
                best = int(np.argmax(p))
                block = [best]
                j = best - 1
                while j >= 0 and p[j] >= 0.5 and j not in det["company_lines"]:
                    block.insert(0, j)
                    j -= 1
                j = best + 1
                while j < len(lines) and p[j] >= 0.5:
                    block.append(j)
                    j += 1
                if field == "address":  # l'adresse ne doit pas reprendre la ligne entreprise
                    block = [b for b in block if b not in det["company_lines"]] or [best]
                out[field] = " ".join(lines[b]["text"].strip() for b in block)
                if field == "company":
                    out[field] = clean_company(out[field])
                det[f"{field}_lines"] = block
                det["confidence"][field] = float(p[best])

        cands = amount_candidates(doc)
        if cands:
            p = self._proba("amount", [c["feats"] for c in cands])[:, 1]
            b = int(np.argmax(p))
            c = cands[b]
            text = c["num"]
            if c["prefix"] and "prefix" in self.models:
                pf = {**c["feats"], "prefix_space": float(" " in c["raw"][:4])}
                if self._proba("prefix", [pf])[0, 1] >= 0.5:
                    text = c["raw"].strip()
            out["total"] = text
            det["total_line"], det["confidence"]["total"] = c["line"], float(p[b])

        dc = date_candidates(doc)
        if dc:
            if "date" in self.models:
                p = self._proba("date", [c["feats"] for c in dc])[:, 1]
            else:
                p = np.ones(len(dc))
            b = int(np.argmax(p))
            out["date"] = dc[b]["raw"]
            det["date_line"], det["confidence"]["date"] = dc[b]["line"], float(p[b])

        return (out, det) if return_details else out

    # ---------------- sauvegarde
    def save(self, path: str | Path):
        with open(path, "wb") as f:
            pickle.dump({"models": self.models, "cols": self.cols}, f)

    @classmethod
    def load(cls, path: str | Path) -> "ReceiptExtractor":
        with open(path, "rb") as f:
            d = pickle.load(f)
        m = cls()
        m.models, m.cols = d["models"], d["cols"]
        return m

    def feature_importance(self, name: str, top: int = 15) -> pd.Series:
        m = self.models[name]
        return pd.Series(m.booster_.feature_importance("gain"), index=self.cols[name]).sort_values(ascending=False).head(top)
