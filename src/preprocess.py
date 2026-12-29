"""Phase 1 - Prétraitement.

Charge une image ou un PDF, puis prépare l'image pour l'OCR :
niveaux de gris -> agrandissement -> redressement (deskew) -> débruitage -> binarisation.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PDF_DPI = 200  # résolution de conversion des pages PDF


def load_pages(path: str | Path, dpi: int = PDF_DPI) -> list[np.ndarray]:
    """Retourne la liste des pages (images BGR). Une image = une seule page."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        from pdf2image import convert_from_path

        pages = convert_from_path(str(path), dpi=dpi)
        return [cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR) for p in pages]
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Impossible de lire l'image : {path}")
    return [img]


def load_pages_from_bytes(data: bytes, filename: str, dpi: int = PDF_DPI) -> list[np.ndarray]:
    """Même chose que load_pages, à partir d'un fichier envoyé dans l'application."""
    if filename.lower().endswith(".pdf"):
        from pdf2image import convert_from_bytes

        pages = convert_from_bytes(data, dpi=dpi)
        return [cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR) for p in pages]
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Fichier image illisible")
    return [img]


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def upscale(gray: np.ndarray, target_width: int = 1000) -> tuple[np.ndarray, float]:
    """Agrandit les petites images : Tesseract lit mal les caractères de moins de ~20 px."""
    h, w = gray.shape[:2]
    if w >= target_width:
        return gray, 1.0
    f = target_width / w
    return cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC), f


def estimate_skew(gray: np.ndarray, max_angle: float = 8.0, step: float = 0.25) -> float:
    """Estime l'inclinaison du texte par « profil de projection ».

    Idée : quand le texte est bien horizontal, la somme de l'encre ligne par ligne
    alterne fortement (lignes de texte / interlignes vides) -> variance maximale.
    On teste les angles de -max_angle à +max_angle et on garde le meilleur.
    """
    small = gray
    if gray.shape[1] > 600:
        f = 600 / gray.shape[1]
        small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = bw.shape
    center = (w / 2, h / 2)

    def score(a: float) -> float:
        M = cv2.getRotationMatrix2D(center, a, 1.0)
        rot = cv2.warpAffine(bw, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        return float(np.var(rot.sum(axis=1)))

    angles = np.arange(-max_angle, max_angle + 1e-9, step)
    scores = [score(a) for a in angles]
    best = float(angles[int(np.argmax(scores))])
    # n'accepte une rotation que si elle améliore nettement l'angle 0
    if scores[int(np.argmax(scores))] < 1.05 * score(0.0):
        return 0.0
    return best


def deskew(gray: np.ndarray, max_angle: float = 10.0) -> tuple[np.ndarray, float]:
    angle = estimate_skew(gray)
    if abs(angle) < 0.3 or abs(angle) > max_angle:  # trop faible ou estimation douteuse
        return gray, 0.0
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated, angle


def binarize(gray: np.ndarray) -> np.ndarray:
    """Binarisation adaptative : seuil calculé localement (robuste aux ombres)."""
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)


def preprocess(img: np.ndarray, mode: str = "gray_deskew") -> tuple[np.ndarray, dict]:
    """Applique le prétraitement.

    Modes (comparés dans scripts/compare_preprocessing.py) :
      raw       : image brute
      gray      : niveaux de gris
      gray_deskew : niveaux de gris + redressement            (RETENU)
      gray_up15   : niveaux de gris + agrandissement x1.5
      gray_up   : niveaux de gris + agrandissement + deskew
      binary_up : gray_up + débruitage + binarisation adaptative
    """
    info = {"scale": 1.0, "angle": 0.0}
    if mode == "raw":
        return img, info
    gray = to_gray(img)
    if mode == "gray":
        return gray, info
    if mode == "gray_deskew":
        gray, info["angle"] = deskew(gray)
        return gray, info
    if mode == "gray_up15":
        gray, info["scale"] = upscale(gray, int(gray.shape[1] * 1.5))
        return gray, info
    gray, info["scale"] = upscale(gray)
    gray, info["angle"] = deskew(gray)
    if mode == "gray_up":
        return gray, info
    if mode == "binary_up":
        den = cv2.fastNlMeansDenoising(gray, None, h=10)
        return binarize(den), info
    raise ValueError(mode)
