from __future__ import annotations
import numpy as np
from dataclasses import dataclass

@dataclass
class Cutpoints:
    """Seuils d'intensité (un axe)."""
    sedentary_max: float
    light_max: float
    moderate_max: float
    vigorous_min: float

# Par défaut (Freedson adultes, 60s)
DEFAULT_COUNTS = Cutpoints(sedentary_max=99, light_max=2019, moderate_max=5998, vigorous_min=5999)
# Ex. mg (à adapter selon protocole)
DEFAULT_MG     = Cutpoints(sedentary_max=50.0, light_max=100.0, moderate_max=400.0, vigorous_min=400.0)

def classify_intensity(ax1: np.ndarray, mode: str, cutpoints: Cutpoints | None = None) -> np.ndarray:
    """
    Codes: 0=non-wear (posé ensuite), 1=sédentaire, 2=légère, 3=modérée, 4=intense.
    Implémentation sûre: 3 seuils → 4 classes, tout > dernier seuil = 4.
    """
    if mode == "counts":
        cp = cutpoints or DEFAULT_COUNTS
        x = np.clip(ax1, 0, None)
    elif mode == "mg":
        cp = cutpoints or DEFAULT_MG
        x = np.abs(ax1)
    else:
        raise ValueError("MODE inconnu. Utiliser 'counts' ou 'mg'.")

    bins = np.array([cp.sedentary_max, cp.light_max, cp.moderate_max], dtype=float)
    cls = np.digitize(x, bins=bins, right=True).astype(np.uint8)  # 0..3
    cls = (cls + 1).astype(np.uint8)                              # 1..4
    cls[cls > 4] = 4
    return cls

def intensity_thresholds(mode: str, cutpoints: Cutpoints | None = None):
    if mode == "counts":
        cp = cutpoints or DEFAULT_COUNTS
    else:
        cp = cutpoints or DEFAULT_MG
    return [cp.sedentary_max, cp.light_max, cp.moderate_max, cp.vigorous_min]

def intensity_label(code: int) -> str:
    code = int(code)
    if code <= 0:  return "non-wear"
    if code == 1:  return "sédentaire"
    if code == 2:  return "légère"
    if code == 3:  return "modérée"
    return "intense"

def intensity_color(code: int) -> str:
    code = int(code)
    palette = {0:"gray", 1:"#bdbdbd", 2:"#8bc34a", 3:"#ff9800", 4:"#e53935"}
    return palette.get(min(max(code, 0), 4), "#e53935")