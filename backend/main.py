"""API web du projet (FastAPI).

    uvicorn backend.main:app --reload --port 8000

Routes :
  GET  /api/health   -> état de l'API
  POST /api/extract  -> envoie une image (JPG/PNG) ou un PDF, reçoit les champs extraits
                        + l'image annotée de chaque page (base64)
  GET  /api/metrics  -> scores du modèle sur le jeu de test (baseline regex vs modèle entraîné)
"""
import base64
import sys
from pathlib import Path

import cv2
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import RESULTS  # noqa: E402
from src.pipeline import annotate, easyocr_available, extract_bytes, get_known_merchants, get_model  # noqa: E402
from src.ocr import get_easyocr  # noqa: E402

app = FastAPI(title="OCR Information Extraction API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
ALLOWED = {".jpg", ".jpeg", ".png", ".pdf"}
MAX_BYTES = 15 * 1024 * 1024


@app.on_event("startup")
def load_model():
    get_model()
    get_known_merchants()
    if easyocr_available():
        get_easyocr()  # chargé une fois au démarrage (le 1er lancement télécharge ~100 Mo de modèles)


@app.get("/api/health")
def health():
    km = get_known_merchants()
    return {"status": "ok", "easyocr": easyocr_available(),
            "fournisseurs_connus": len(km.companies) if km else 0}


@app.post("/api/extract")
async def extract(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(400, "Format non supporté (JPG, PNG ou PDF)")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Fichier trop volumineux (15 Mo max)")
    try:
        result, pages = extract_bytes(data, file.filename)
    except Exception as e:  # fichier corrompu, PDF illisible...
        raise HTTPException(422, f"Impossible de traiter le fichier : {e}")
    images, scans = [], []
    for p in pages:
        ok, buf = cv2.imencode(".jpg", annotate(p), [cv2.IMWRITE_JPEG_QUALITY, 85])
        images.append("data:image/jpeg;base64," + base64.b64encode(buf).decode())
        # pour l'animation de lecture : image redressée sans dessin + positions (en pixels de cette image)
        ok, raw = cv2.imencode(".jpg", p["gray"], [cv2.IMWRITE_JPEG_QUALITY, 85])
        h, w = p["gray"].shape[:2]
        scans.append({
            "image": "data:image/jpeg;base64," + base64.b64encode(raw).decode(),
            "width": w, "height": h,
            "lines": {name: [[round(v, 1) for v in l["box"]] for l in d["lines"]] for name, d in p["docs"].items()},
            "fields": {f: [[round(v, 1) for v in b] for b in boxes] for f, boxes in p["marks"].items()},
        })
    ocr_text = [{name: "\n".join(l["text"] for l in d["lines"]) for name, d in p["docs"].items()} for p in pages]
    return {"filename": file.filename, **result, "images": images, "scans": scans, "ocr_text": ocr_text}


def _csv(name: str, **kw) -> list[dict]:
    p = RESULTS / name
    if not p.exists():
        return []
    return pd.read_csv(p, **kw).fillna("").to_dict(orient="records")


def _importance(name: str, top: int = 10) -> list[dict]:
    p = RESULTS / f"importance_{name}.csv"
    if not p.exists():
        return []
    s = pd.read_csv(p, index_col=0).iloc[:, 0]
    s = (s / s.sum()).sort_values(ascending=False).head(top)  # part de l'importance totale
    return [{"feature": k, "part": round(float(v), 4)} for k, v in s.items()]


@app.get("/api/metrics")
def metrics():
    return {"rows": _csv("comparaison_finale.csv")}


@app.get("/api/report")
def report():
    """Tout ce qui justifie les choix du projet, pour l'onglet « Modèle & performances »."""
    model = get_model()
    return {
        "models": [{"name": k, "n_features": int(m.n_features_in_), "n_trees": int(m.n_estimators)}
                   for k, m in model.models.items()],
        "comparison": _csv("comparaison_finale.csv"),
        "ocr_improvement": _csv("easyocr_scores.csv"),
        "ablation": _csv("scores_lightgbm.csv"),
        "cv": _csv("cv_5plis.csv"),
        "preprocessing": _csv("pretraitement_comparaison.csv"),
        "importance": {k: _importance(k) for k in ["line", "amount", "date"]},
    }


# En production, l'API sert aussi l'interface React compilée (frontend/dist)
DIST = ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = (DIST / path).resolve()
        if path and f.is_file() and DIST.resolve() in f.parents:  # fichiers de public/ (exemples, favicon...)
            return FileResponse(f)
        return FileResponse(DIST / "index.html")
