from __future__ import annotations
import numpy as np

CUTPOINTS_COUNTS = dict(sedentary_max=99, light_max=2019, moderate_max=5998, vigorous_min=5999)
CUTPOINTS_MG     = dict(sedentary_max=50.0, light_max=100.0, moderate_max=400.0, vigorous_min=400.0)

def classify_intensity(ax1: np.ndarray, mode: str) -> np.ndarray:
    """
    Codes: 0=non-wear (posé ensuite), 1=sédentaire, 2=légère, 3=modérée, 4=intense
    """
    if mode == "counts":
        bins = np.array([
            CUTPOINTS_COUNTS["sedentary_max"],
            CUTPOINTS_COUNTS["light_max"],
            CUTPOINTS_COUNTS["moderate_max"],
            CUTPOINTS_COUNTS["vigorous_min"]
        ], dtype=float)
        x = np.clip(ax1, 0, None)
    elif mode == "mg":
        bins = np.array([
            CUTPOINTS_MG["sedentary_max"],
            CUTPOINTS_MG["light_max"],
            CUTPOINTS_MG["moderate_max"],
            CUTPOINTS_MG["vigorous_min"]
        ], dtype=float)
        x = np.abs(ax1)
    else:
        raise ValueError("MODE inconnu. Utiliser 'counts' ou 'mg'.")
    cls = np.digitize(x, bins=bins, right=True).astype(np.uint8)  # 0..3
    return (cls + 1).astype(np.uint8)

def intensity_thresholds(mode: str):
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
    return {0:"non-wear",1:"sédentaire",2:"légère",3:"modérée",4:"intense"}[code]

def intensity_color(code: int) -> str:
    return {0:"gray",1:"#bdbdbd",2:"#8bc34a",3:"#ff9800",4:"#e53935"}[code]