"""Post-correction de l'OCR : corrige les fautes de lecture de Tesseract avec un lexique.

Le lexique est construit UNIQUEMENT à partir des reçus d'entraînement (texte annoté + réponses),
jamais à partir des reçus de test. Deux niveaux, utilisables séparément :

  1. MOTS   : un mot lu par Tesseract absent du lexique (« HARMONT ») est remplacé par le mot
              connu le plus proche (« HARMONI »), si la différence est très petite
              (1 lettre pour un mot de 4 à 7 lettres, 2 lettres à partir de 8).
  2. LIGNES : une ligne presque identique (seuil de ressemblance réglable, 90 % par défaut) à un nom d'entreprise ou à
              une ligne d'adresse déjà vus à l'entraînement est remplacée par la version connue.
              C'est l'équivalent d'une base de « marchands connus ».
              Les lignes qui contiennent un montant ou une date ne sont jamais modifiées.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

from .rules import AMOUNT_RE, DATE_RE

WORD_RE = re.compile(r"[A-Za-z]{4,}")


class OcrCorrector:
    def __init__(self, words: bool = True, lines: bool = True, line_cutoff: int = 90):
        self.use_words, self.use_lines, self.line_cutoff = words, lines, line_cutoff
        self.vocab: Counter = Counter()
        self.known_lines: list[str] = []

    # -------------------------------------------------------------- apprentissage du lexique
    def fit(self, gt_docs: list[dict], labels: list[dict]) -> "OcrCorrector":
        for d in gt_docs:
            for l in d["lines"]:
                self.vocab.update(w.upper() for w in WORD_RE.findall(l["text"]))
        known = set()
        for d, lab in zip(gt_docs, labels):
            comp, addr = lab.get("company", "").upper(), lab.get("address", "").upper()
            for l in d["lines"]:
                t = l["text"].strip().upper()
                if len(t) < 8 or not re.search("[A-Z]", t):
                    continue
                # on ne retient que les lignes qui font partie du nom ou de l'adresse
                if (comp and fuzz.partial_ratio(t, comp) >= 95) or (addr and fuzz.partial_ratio(t, addr) >= 95):
                    known.add(t)
        self.known_lines = sorted(known)
        self._vocab_list = list(self.vocab)
        return self

    # -------------------------------------------------------------- correction
    def _fix_word(self, w: str) -> str:
        u = w.upper()
        if u in self.vocab:
            return w
        max_d = 1 if len(u) < 8 else 2
        cands = process.extract(u, self._vocab_list, scorer=Levenshtein.distance,
                                score_cutoff=max_d, limit=5)
        if not cands:
            return w
        best_d = min(c[1] for c in cands)
        best = [c for c in cands if c[1] == best_d]
        # en cas d'égalité, le mot le plus fréquent ; refus si deux mots aussi fréquents
        best.sort(key=lambda c: -self.vocab[c[0]])
        if len(best) > 1 and self.vocab[best[0][0]] == self.vocab[best[1][0]]:
            return w
        return best[0][0]

    def _fix_line(self, text: str) -> str:
        if AMOUNT_RE.search(text) or DATE_RE.search(text):
            return text
        if self.use_lines and len(text.strip()) >= 8 and self.known_lines:
            hit = process.extractOne(text.upper().strip(), self.known_lines, scorer=fuzz.ratio, score_cutoff=self.line_cutoff)
            if hit:
                return hit[0]
        if self.use_words:
            text = WORD_RE.sub(lambda m: self._fix_word(m.group(0)), text)
        return text

    def correct(self, doc: dict) -> dict:
        d = json.loads(json.dumps(doc))
        for l in d["lines"]:
            l["text"] = self._fix_line(l["text"])
        return d

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps({"vocab": self.vocab, "known_lines": self.known_lines,
                                          "words": self.use_words, "lines": self.use_lines,
                                          "line_cutoff": self.line_cutoff}))

    @classmethod
    def load(cls, path: str | Path) -> "OcrCorrector":
        d = json.loads(Path(path).read_text())
        c = cls(d["words"], d["lines"], d.get("line_cutoff", 90))
        c.vocab, c.known_lines = Counter(d["vocab"]), d["known_lines"]
        c._vocab_list = list(c.vocab)
        return c
