"""Rassemble les scores (baseline regex vs modèle entraîné) dans un tableau et une figure."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import RESULTS  # noqa: E402

METHODS = [("regex", "Baseline regex (cahier des charges)"),
           ("bilstm", "Code GitHub : BiLSTM (zzzDavid/ICDAR-2019-SROIE)"),
           ("final", "Notre modèle (features + LightGBM)"),
           ("complet", "Modèle final (+ fournisseurs connus ; fusion Tesseract + EasyOCR en bout en bout)")]
OCR = [("gt", "OCR annoté"), ("tesseract", "Bout en bout (OCR réel)")]
FIELDS = ["company", "date", "address", "total", "moyenne"]
LABELS = ["Entreprise", "Date", "Adresse", "Total", "Moyenne"]
COLORS = ["#c4c4c4", "#7a7a7a", "#9ec3f0", "#257de0"]  # baselines en gris, nos modèles en bleu

# une méthode n'est incluse que si ses scores existent (ex. BiLSTM entraîné sur Colab GPU)
METHODS = [(m, n) for m, n in METHODS if all((RESULTS / f"scores_{m}_{o}.csv").exists() for o, _ in OCR)]
ALL = ["regex", "bilstm", "final", "complet"]
COLORS = [COLORS[ALL.index(m)] for m, _ in METHODS]
rows = []
for m, mname in METHODS:
    for o, oname in OCR:
        df = pd.read_csv(RESULTS / f"scores_{m}_{o}.csv", index_col=0)
        rows.append({"methode": mname, "ocr": oname, **{lab: round(df.loc[f, "f1"], 3) for f, lab in zip(FIELDS, LABELS)}})
table = pd.DataFrame(rows)
table.to_csv(RESULTS / "comparaison_finale.csv", index=False)
print(table.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
x = np.arange(len(LABELS))
w = 0.8 / len(METHODS)
for ax, (o, oname) in zip(axes, OCR):
    for i, (m, mname) in enumerate(METHODS):
        vals = table[(table.methode == mname) & (table.ocr == oname)][LABELS].values[0]
        bars = ax.bar(x + (i - (len(METHODS) - 1) / 2) * w, vals, w - 0.02, color=COLORS[i], label=mname)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=6.5, color="#333")
    ax.set_title(f"Test SROIE - {oname}", fontsize=11)
    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, 1.08)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
axes[0].set_ylabel("F1 (correspondance exacte)")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="lower center", ncol=2)
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.savefig(RESULTS / "comparaison_f1.png", dpi=150)
print("figure ->", RESULTS / "comparaison_f1.png")
