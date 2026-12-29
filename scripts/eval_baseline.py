"""Évalue la baseline regex sur le jeu de test, avec l'OCR annoté (parfait) et avec Tesseract."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baseline_regex import extract_regex  # noqa: E402
from src.common import CACHE, RESULTS, split_keys  # noqa: E402
from src.evaluate import score  # noqa: E402

if __name__ == "__main__":
    _, test = split_keys()
    for src in ["gt", "tesseract"]:
        preds = {k: extract_regex(json.loads((CACHE / src / f"{k}.json").read_text())) for k in test}
        df = score(preds, test)
        print(f"== Baseline regex | OCR = {src}\n{df}\n")
        df.to_csv(RESULTS / f"scores_regex_{src}.csv")
        (RESULTS / f"preds_regex_{src}.json").write_text(json.dumps(preds, indent=1, ensure_ascii=False))
