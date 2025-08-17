from __future__ import annotations
import numpy as np

# paramètres par défaut (peuvent être importés depuis main si besoin)
ZERO_THRESH_COUNTS = 0.0
ZERO_THRESH_MG     = 5.0
SPIKE_THRESH_COUNTS = 100.0
SPIKE_THRESH_MG     = 50.0

def rle(a: np.ndarray):
    a = np.asarray(a)
    if a.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=a.dtype)
    idx = np.flatnonzero(np.r_[True, a[1:] != a[:-1], True])
    lengths = np.diff(idx)
    starts = idx[:-1]
    values = a[starts]
    return starts, lengths, values

def minutes_to_samples(minutes: float, epoch_seconds: int) -> int:
    return int(round((minutes * 60.0) / epoch_seconds))

def non_wear_choi(ax1: np.ndarray, mode: str, min_len_samp: int, spike_tol_samp: int, flank_samp: int) -> np.ndarray:
    zero = ZERO_THRESH_COUNTS if mode == "counts" else ZERO_THRESH_MG
    inactive = (np.abs(ax1) <= zero)
    starts, lengths, values = rle(inactive)
    inactive_filled = inactive.copy()
    for i in range(1, len(values) - 1):
        if values[i] == 0 and lengths[i] <= spike_tol_samp:
            if values[i-1] == 1 and values[i+1] == 1:
                if lengths[i-1] >= flank_samp and lengths[i+1] >= flank_samp:
                    s, e = starts[i], starts[i] + lengths[i]
                    inactive_filled[s:e] = True
    s2, l2, v2 = rle(inactive_filled)
    nonwear = np.zeros(ax1.size, dtype=bool)
    for s, L, v in zip(s2, l2, v2):
        if v == 1 and L >= min_len_samp:
            nonwear[s:s+L] = True
    return nonwear

def non_wear_strict(ax1: np.ndarray, mode: str, min_len_samp: int) -> np.ndarray:
    inactive = (ax1 <= ZERO_THRESH_COUNTS) if mode == "counts" else (np.abs(ax1) <= ZERO_THRESH_MG)
    s, L, v = rle(inactive)
    nonwear = np.zeros(ax1.size, dtype=bool)
    for st, ln, val in zip(s, L, v):
        if val == 1 and ln >= min_len_samp:
            nonwear[st:st+ln] = True
    return nonwear

def non_wear_tolerant(ax1: np.ndarray, mode: str, min_len_samp: int, spike_tol_samp: int) -> np.ndarray:
    """
    Détection non-wear « tolérante » (type NHANES / Troiano).

    Marque comme non-wear toute séquence d’inactivité d’au moins `min_len_samp` échantillons,
    en autorisant de courts « spikes » d’activité (<= `spike_tol_samp` échantillons) insérés
    au sein de la séquence, à condition qu’ils soient de faible amplitude. L’algo procède via
    un RLE (run-length encoding) : on comble d’abord les spikes admissibles, puis on étiquette
    comme non-wear tous les runs inactifs de longueur suffisante.

    Paramètres
    ----------
    ax1 : np.ndarray
        Série 1-axe (counts/min ou mg) échantillonnée à l’epoch du fichier.
    mode : {'counts', 'mg'}
        Sélectionne les seuils d’inactivité et de spike :
        - 'counts' : inactive si `ax1 <= ZERO_THRESH_COUNTS` (souvent 0),
          spikes faibles si `max(|ax1|) <= SPIKE_THRESH_COUNTS` (souvent 100 cpm).
        - 'mg'     : inactive si `|ax1| <= ZERO_THRESH_MG` (ex. 5 mg),
          spikes faibles si `max(|ax1|) <= SPIKE_THRESH_MG` (ex. 50 mg).
    min_len_samp : int
        Longueur minimale (en **échantillons**) d’une séquence inactive pour être qualifiée non-wear.
        Exemple : 60 min à epoch=60 s ⇒ 60.
    spike_tol_samp : int
        Tolérance maximale (en **échantillons**) pour les segments « actifs » courts insérés dans
        l’inactivité. Exemple : 2 min à epoch=60 s ⇒ 2.

    Retour
    ------
    np.ndarray
        Masque booléen de même longueur que `ax1` où `True` = non-wear.

    Notes
    -----
    - Implémente la logique NHANES/Troiano (≥60 min d’inactivité, tolérance de 1–2 min de faible activité).
    - Les paramètres en minutes doivent être convertis en échantillons **en amont** selon l’epoch.
    - L’étape RLE permet une implémentation vectorisée : comblement des spikes admissibles, puis
      sélection des runs inactifs de longueur ≥ `min_len_samp`.

    Références
    ----------
    Troiano RP, et al. Physical activity in the United States measured by accelerometer.
    Med Sci Sports Exerc. 2008;40(1):181–188. (protocole NHANES 60 min avec tolérance 1–2 min)
    """
    if mode == "counts":
        inactive = (ax1 <= ZERO_THRESH_COUNTS)
        spike_thresh = SPIKE_THRESH_COUNTS
    else:
        inactive = (np.abs(ax1) <= ZERO_THRESH_MG)
        spike_thresh = SPIKE_THRESH_MG
    starts, lengths, values = rle(inactive)
    inactive_filled = inactive.copy()
    for i in range(1, len(values) - 1):
        if values[i] == 0 and lengths[i] <= spike_tol_samp:
            if values[i-1] == 1 and values[i+1] == 1:
                s, e = starts[i], starts[i] + lengths[i]
                if np.nanmax(np.abs(ax1[s:e])) <= spike_thresh:
                    inactive_filled[s:e] = True
    s2, l2, v2 = rle(inactive_filled)
    nonwear = np.zeros(ax1.size, dtype=bool)
    for s, L, v in zip(s2, l2, v2):
        if v == 1 and L >= min_len_samp:
            nonwear[s:s+L] = True
    return nonwear

def compute_nonwear(ax1: np.ndarray, mode: str, algo: str, epoch_seconds: int,
                    choi_min=90, choi_spike=2, choi_flank=30, nw60_min=60, nw60_spike=2) -> np.ndarray:
    from .nonwear import minutes_to_samples as mts
    if algo == "choi90":
        return non_wear_choi(ax1, mode, mts(choi_min, epoch_seconds), mts(choi_spike, epoch_seconds), mts(choi_flank, epoch_seconds))
    elif algo == "strict60":
        return non_wear_strict(ax1, mode, mts(nw60_min, epoch_seconds))
    elif algo == "tolerant60":
        return non_wear_tolerant(ax1, mode, mts(nw60_min, epoch_seconds), mts(nw60_spike, epoch_seconds))
    else:
        raise ValueError("NONWEAR_ALGO inconnu (choisir 'choi90', 'strict60', 'tolerant60').")