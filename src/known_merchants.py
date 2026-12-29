"""Base de fournisseurs connus : normalise l'entreprise et l'adresse prédites.

Construite UNIQUEMENT à partir des réponses des reçus d'entraînement (jamais du test).
Si l'entreprise prédite ressemble fortement (≥ 90 %) à une entreprise connue, on renvoie
l'orthographe de la fiche ; même chose pour l'adresse (≥ 85 %). Corrige à la fois les fautes
de l'OCR et les petites différences de saisie (espaces, ponctuation) pour les magasins déjà vus.
Pour un magasin jamais vu, la prédiction est laissée telle quelle.

Seuils fixés à l'avance, sans les régler sur le jeu de test.
"""
from __future__ import annotations

import json
from pathlib import Path

from rapidfuzz import fuzz, process

COMPANY_CUTOFF = 90
ADDRESS_CUTOFF = 85


def _key(s: str) -> str:
    return " ".join(str(s).upper().split())


class KnownMerchants:
    def __init__(self, company_cutoff: int = COMPANY_CUTOFF, address_cutoff: int = ADDRESS_CUTOFF):
        self.company_cutoff, self.address_cutoff = company_cutoff, address_cutoff
        self.companies: list[str] = []
        self.addresses: list[str] = []

    def fit(self, labels: list[dict]) -> "KnownMerchants":
        self.companies = sorted({_key(l["company"]) for l in labels if l.get("company")})
        self.addresses = sorted({_key(l["address"]) for l in labels if l.get("address")})
        return self

    def normalize(self, pred: dict) -> tuple[dict, dict]:
        """Renvoie (prédiction normalisée, infos {champ: fiche utilisée})."""
        out, used = dict(pred), {}
        for field, refs, cut in [("company", self.companies, self.company_cutoff),
                                 ("address", self.addresses, self.address_cutoff)]:
            v = _key(pred.get(field, ""))
            if len(v) < 5 or not refs:
                continue
            hit = process.extractOne(v, refs, scorer=fuzz.ratio, score_cutoff=cut)
            if hit:
                out[field], used[field] = hit[0], round(hit[1], 1)
        return out, used

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(self.__dict__, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "KnownMerchants":
        k = cls()
        k.__dict__.update(json.loads(Path(path).read_text()))
        return k
