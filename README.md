# Sujet 4 : OCR-Based Information Extraction from Images and PDFs

Application web (React + FastAPI) qui extrait **entreprise, date, adresse et total** de reçus et factures (images ou PDF).
Pipeline complet de vision : prétraitement → OCR (Tesseract + EasyOCR) et extraction de caractéristiques →
apprentissage (LightGBM) → reconnaissance (fusion + fournisseurs connus), entraîné sur le dataset public
**SROIE (ICDAR 2019)**, sur CPU.

## Aperçu

| Lecture en direct | Résultat |
|---|---|
| ![Le faisceau lit le ticket, puis LightGBM choisit les 4 champs](docs/captures/lecture.png) | ![Champs extraits avec leur origine et leur confiance](docs/captures/resultat.png) |

![Scores F1 sur les 126 tickets de test](docs/captures/scores.png)

## Résultats (test SROIE, 126 reçus, F1 en correspondance exacte)

| Méthode | OCR | Entreprise | Date | Adresse | Total | Moyenne |
|---|---|---|---|---|---|---|
| Baseline regex (cahier des charges) | annoté | 0.746 | 0.992 | 0.614 | 0.722 | 0.768 |
| Code GitHub : BiLSTM (zzzDavid/ICDAR-2019-SROIE) | annoté | 0.736 | 0.937 | 0.598 | 0.779 | 0.762 |
| Notre modèle (features + LightGBM) | annoté | 0.786 | 0.992 | 0.683 | 0.968 | 0.857 |
| **Modèle final** (+ fournisseurs connus) | annoté | **0.778** | **0.992** | **0.722** | **0.968** | **0.865** |
| Baseline regex (cahier des charges) | bout en bout | 0.316 | 0.785 | 0.238 | 0.577 | 0.479 |
| Code GitHub : BiLSTM (zzzDavid/ICDAR-2019-SROIE) | Tesseract | 0.235 | 0.694 | 0.249 | 0.400 | 0.395 |
| Notre modèle (features + LightGBM) | Tesseract | 0.351 | 0.785 | 0.271 | 0.831 | 0.559 |
| **Modèle final** (fusion Tesseract + EasyOCR + fournisseurs connus) | bout en bout | **0.659** | **0.807** | **0.579** | **0.841** | **0.721** |

- **Fusion de 2 OCR** : Tesseract et EasyOCR lisent la même image ; le même LightGBM extrait les champs de chaque
  lecture ; on garde, champ par champ, la valeur qui correspond à un fournisseur connu, sinon la plus sûre (`src/fusion.py`).
- **Base de fournisseurs connus** (`src/known_merchants.py`) : noms et adresses tirés des seules réponses des 500 reçus
  d'entraînement. Le gain vient surtout des magasins déjà vus (91 reçus de test sur 126 : moyenne 0.783) ; sur les
  35 magasins jamais vus, la moyenne est 0.563 (0.496 avec Tesseract seul).
- Détail des variantes : `results/easyocr_scores.csv` et `results/postcorrection_scores.csv`.

Baseline GitHub (BiLSTM de zzzDavid/ICDAR-2019-SROIE) : entraîné sur GPU (Google Colab, T4) avec
`notebooks/baseline_github_bilstm_colab.ipynb`, hyperparamètres d'origine (1500 itérations, batch 16),
même découpage 500 / 126. À OCR égal (Tesseract), notre modèle LightGBM le dépasse de +9.5 points
de F1 moyen sur le texte annoté (0.857 contre 0.762) et de +16.4 points en bout en bout (0.559 contre 0.395).

## Structure

```
backend/main.py        API FastAPI : /api/extract, /api/report, /api/health (+ sert l'app React compilée)
frontend/              Application React (Vite)
  src/App.jsx            onglets Extraction / Pipeline (4 phases) / Performances
  src/components/        Extraction.jsx, Pipeline.jsx, Performance.jsx
src/                   Pipeline ML
  preprocess.py          phase 1 : PDF → image, gris, redressement
  ocr.py                 phase 2a : Tesseract et EasyOCR (lignes + boîtes)
  features.py            phase 2b : features mise en page / visuelles / texte / contexte
  model.py               phases 3-4 : 4 classifieurs LightGBM + décodage
  fusion.py              phase 4 : fusion des 2 lectures OCR
  known_merchants.py     base de fournisseurs connus (construite sur l'entraînement)
  postcorrect.py         expérience : correction des mots / lignes de l'OCR
  baseline_regex.py      baseline du cahier des charges
  evaluate.py            F1 par champ (protocole SROIE)
github_baseline/       BiLSTM repris du dépôt GitHub (licence MIT), même split que nos méthodes
scripts/               get_data.sh, run_ocr.py, train.py, eval_baseline.py, compare_preprocessing.py, make_report.py
models/extractor.pkl   modèle entraîné
models/known_merchants.json  base de fournisseurs connus
results/               scores, comparaisons, importances des features, figure
notebooks/             notebook Colab pour la baseline GitHub
samples/               reçus d'exemple (images + PDF)
```

## Lancer l'application

### 1. Prérequis système
- **Python 3.10+** et **Node.js 18+**
- **Tesseract OCR** et **Poppler** (pour lire les PDF)
  - Windows : installer Tesseract (build UB Mannheim) et Poppler, puis ajouter leurs dossiers `bin` au `PATH`
  - Ubuntu / Colab : `sudo apt-get install tesseract-ocr poppler-utils`

### 2. Backend
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/Mac : source .venv/bin/activate)
pip install -r requirements.txt
uvicorn backend.main:app --port 8000
```
Au **premier** lancement, EasyOCR télécharge ses modèles (~100 Mo, une seule fois). Sans EasyOCR installé,
l'application fonctionne quand même, avec Tesseract seul.

### 3. Frontend
**Mode développement** (rechargement automatique), dans un 2e terminal :
```bash
cd frontend
npm install
npm run dev                     # http://localhost:5173  (les appels /api vont vers le port 8000)
```
**Mode démo** (un seul serveur) : `cd frontend && npm run build`, puis ouvrir http://localhost:8000.

## Réentraîner (optionnel)
```bash
bash scripts/get_data.sh            # télécharge SROIE (version corrigée zzzDavid)
python scripts/run_ocr.py           # OCR Tesseract de tous les reçus (mis en cache dans data/cache)
python scripts/compare_preprocessing.py
python scripts/eval_baseline.py     # baseline regex
python scripts/train.py             # LightGBM + ablation + validation croisée 5 plis
python scripts/eval_postcorrection.py  # expérience : correction de l'OCR
python scripts/run_easyocr.py test     # EasyOCR sur les 126 reçus de test (≈ 20 min sur CPU)
python scripts/eval_easyocr.py      # fusion des 2 OCR + fournisseurs connus (scores du modèle final)
python scripts/make_report.py       # tableau comparatif + figure
```

## Données et crédits

- Dataset : **SROIE** (ICDAR 2019 Robust Reading Challenge on Scanned Receipts OCR and Information Extraction),
  version corrigée du dépôt [zzzDavid/ICDAR-2019-SROIE](https://github.com/zzzDavid/ICDAR-2019-SROIE).
  Les images ne sont pas incluses : `bash scripts/get_data.sh` les télécharge.
  `data/cache/` contient seulement le texte déjà lu par les OCR, pour réentraîner sans relancer l'OCR.
- Baseline GitHub : BiLSTM du même dépôt (licence MIT), dans `github_baseline/`.
- Référence : Z. Huang et al., *ICDAR2019 Competition on Scanned Receipt OCR and Information Extraction*, arXiv:2103.10213.
