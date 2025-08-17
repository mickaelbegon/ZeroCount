from __future__ import annotations
import numpy as np

#CUTPOINTS_COUNTS = dict(sedentary_max=99, light_max=2019, moderate_max=5998, vigorous_min=5999)
CUTPOINTS_COUNTS = dict(sedentary_max=99, light_max=2295, moderate_max=4011, vigorous_min=4012) #Evenson
CUTPOINTS_MG     = dict(sedentary_max=50.0, light_max=100.0, moderate_max=400.0, vigorous_min=400.0)

def classify_intensity(ax1: np.ndarray, mode: str) -> np.ndarray:
    """
    Codes: 0=non-wear (posé ensuite), 1=sédentaire, 2=légère, 3=modérée, 4=intense
    Implémentation sûre: 3 seuils → 4 classes, tout > dernier seuil = 4.
    """
    if mode == "counts":
        # 3 SEUILS: sed_max, light_max, moderate_max  →  classes 1..4
        bins = np.array([
            CUTPOINTS_COUNTS["sedentary_max"],
            CUTPOINTS_COUNTS["light_max"],
            CUTPOINTS_COUNTS["moderate_max"]
        ], dtype=float)
        x = np.clip(ax1, 0, None)
    elif mode == "mg":
        bins = np.array([
            CUTPOINTS_MG["sedentary_max"],
            CUTPOINTS_MG["light_max"],
            CUTPOINTS_MG["moderate_max"]
        ], dtype=float)
        x = np.abs(ax1)
    else:
        raise ValueError("MODE inconnu. Utiliser 'counts' ou 'mg'.")

    cls = np.digitize(x, bins=bins, right=True).astype(np.uint8)  # 0..3
    cls = (cls + 1).astype(np.uint8)                              # 1..4
    # clamp par sûreté
    cls[cls > 4] = 4
    return cls

def intensity_thresholds(mode: str):
    # Pour l’affichage, on garde les 4 repères (sed, light, mod, vig_min)
    return ([
        CUTPOINTS_COUNTS["sedentary_max"],
        CUTPOINTS_COUNTS["light_max"],
        CUTPOINTS_COUNTS["moderate_max"],
        CUTPOINTS_COUNTS["vigorous_min"]
    ] if mode == "counts" else [
        CUTPOINTS_MG["sedentary_max"],
        CUTPOINTS_MG["light_max"],
        CUTPOINTS_MG["moderate_max"],
        CUTPOINTS_MG["vigorous_min"]
    ])

def intensity_label(code: int) -> str:
    code = int(code)
    if code <= 0:  return "non-wear"
    if code == 1:  return "sédentaire"
    if code == 2:  return "légère"
    if code == 3:  return "modérée"
    return "intense"  # >=4

def intensity_color(code: int) -> str:
    code = int(code)
    palette = {0:"gray", 1:"#bdbdbd", 2:"#8bc34a", 3:"#ff9800", 4:"#e53935"}
    return palette.get(min(max(code, 0), 4), "#e53935")