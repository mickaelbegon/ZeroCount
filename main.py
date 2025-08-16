#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch non-wear + intensités (1 min) avec debug plotting
-------------------------------------------------------
- 3 algorithmes non-wear disponibles:
    * "choi90"     : >=90 min d'inactivité, tolère petits spikes (1–2 min) si encadrés (Choi-like)
    * "strict60"   : >=60 min strictes d'inactivité (Troiano zeros)
    * "tolerant60" : >=60 min avec tolérance de spikes (1–2 min) faibles

- Fenêtre temporelle conservée : 07:00 → 23:00 (inclus)
- Classification intensités (counts par défaut, option mg)
- Export Parquet par fichier (lecture très rapide pour débogage)
- Résumés par fichier×jour + agrégé global
- DEBUG : figures avec seuils + périodes d'intensité colorées + non-wear

DÉPENDANCES :
    pip install pandas numpy pyarrow joblib matplotlib
"""

from __future__ import annotations
import os
import math
import glob
import numpy as np
import pandas as pd
from datetime import time
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# =========================
# CONFIG UTILISATEUR
# =========================
INPUT_DIR   = "data_csv"          # dossier contenant ~1100 .csv
OUTPUT_DIR  = "out_accel"         # dossier de sortie
PARQUET_DIR = os.path.join(OUTPUT_DIR, "parquet_data")
DEBUG_DIR   = os.path.join(OUTPUT_DIR, "debug_plots")

# Nombre de jobs parallèles
N_JOBS = max(1, os.cpu_count() - 1)

# Mode de mesure et coupe-points d'intensité
#   MODE="counts"  -> coupe-points Freedson (adultes) [axe1=counts/min]
#   MODE="mg"      -> coupe-points bruts en milli-g (proxy 1 axe ; ajustez selon protocole)
MODE = "counts"  # "counts" ou "mg"

# Choix de l'algorithme non-wear
#   "choi90", "strict60", "tolerant60"
NONWEAR_ALGO = "tolerant60"

# --- Coupe-points d'intensité ---
CUTPOINTS_COUNTS = {
    "sedentary_max": 99,
    "light_max":     2019,
    "moderate_max":  5998,
    "vigorous_min":  5999
}

CUTPOINTS_MG = {
    "sedentary_max": 50.0,
    "light_max":     100.0,
    "moderate_max":  400.0,
    "vigorous_min":  400.0  # borne inf ; on répète pour cohérence d'API
}

# --- Paramètres non-wear ---
# Variante Choi-like (plus permissive, fenêtre 90 min)
NONWEAR_MIN_LEN_90  = 90
SPIKE_TOLERANCE_MAX = 2
FLANK_LEN           = 30

# Variante 60 min
NONWEAR_MIN_LEN_60  = 60

# Seuil d'inactivité "zéro"
ZERO_THRESH_COUNTS = 0.0
ZERO_THRESH_MG     = 5.0    # mg
# Seuils de "spike faible" (pour tolerant60)
SPIKE_THRESH_COUNTS = 100.0
SPIKE_THRESH_MG     = 50.0

# Colonne(s) attendues côté CSV (insensibles à la casse / espaces)
CANDIDATE_AXIS1_COLS = ["axis1", "axe1", "accel_axis1", "accel1", "a1", "axis_1"]
CANDIDATE_DATE_COLS  = ["datetime", "date_time", "timestamp", "jour_heure"]
CANDIDATE_JOUR_COL   = ["jour", "date"]
CANDIDATE_HEURE_COL  = ["heure", "time"]

# Fenêtre journalière conservée
KEEP_START = time(7, 0)
KEEP_END   = time(23, 0)  # inclus

# DEBUG plotting
DEBUG = True                # mettre False pour désactiver
DEBUG_MAX_PLOTS = 6         # nombre max de figures à générer (toutes sources confondues)

# =========================
# OUTILS GÉNÉRAUX
# =========================

def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df

def _find_first_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None

def _build_datetime(df: pd.DataFrame) -> pd.Series:
    """
    Crée une colonne datetime à partir de :
    - une colonne unique (ex: 'datetime')
    - sinon 2 colonnes 'jour' + 'heure'
    """
    dt_col = _find_first_col(df, CANDIDATE_DATE_COLS)
    if dt_col is not None:
        return pd.to_datetime(df[dt_col], errors="coerce", utc=False, infer_datetime_format=True)

    col_jour  = _find_first_col(df, CANDIDATE_JOUR_COL)
    col_heure = _find_first_col(df, CANDIDATE_HEURE_COL)
    if col_jour is None or col_heure is None:
        raise ValueError("Colonnes de date/heure introuvables. Fournir soit 'datetime' soit 'jour' + 'heure'.")
    return pd.to_datetime(df[col_jour].astype(str) + " " + df[col_heure].astype(str),
                          errors="coerce", utc=False, infer_datetime_format=True)

def _rle(bool_array: np.ndarray):
    """
    Run-Length Encoding sur booléen 1D → (starts, lengths, values)
    values: 0/1
    """
    if bool_array.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=np.int8)
    y = bool_array.astype(np.int8)
    idx = np.flatnonzero(np.r_[True, y[1:] != y[:-1], True])
    lengths = np.diff(idx)
    starts = idx[:-1]
    values = y[starts]
    return starts, lengths, values

# =========================
# NON-WEAR ALGORITHMS
# =========================

def non_wear_choi90(ax1: np.ndarray, mode: str) -> np.ndarray:
    """
    Choi-like:
      - inactive = |ax1| <= zero_thresh
      - comble les spikes actifs (<=2 min) s'ils sont encadrés de >=30 min d'inactivité
      - non-wear si run inactif >= 90 min
    """
    zero_thresh = ZERO_THRESH_COUNTS if mode == "counts" else ZERO_THRESH_MG
    n = ax1.size
    if n == 0:
        return np.zeros(0, dtype=bool)

    inactive = (np.abs(ax1) <= zero_thresh)

    starts, lengths, values = _rle(inactive)
    inactive_filled = inactive.copy()

    for i in range(1, len(values) - 1):
        if values[i] == 0 and lengths[i] <= SPIKE_TOLERANCE_MAX:
            if values[i-1] == 1 and values[i+1] == 1:
                left_len, right_len = lengths[i-1], lengths[i+1]
                if left_len >= FLANK_LEN and right_len >= FLANK_LEN:
                    s = starts[i]; e = s + lengths[i]
                    inactive_filled[s:e] = True

    s2, l2, v2 = _rle(inactive_filled)
    nonwear = np.zeros(n, dtype=bool)
    for s, L, v in zip(s2, l2, v2):
        if v == 1 and L >= NONWEAR_MIN_LEN_90:
            nonwear[s:s+L] = True
    return nonwear

def non_wear_60_strict(ax1: np.ndarray, mode: str) -> np.ndarray:
    """
    Troiano strict 60:
      - counts : ax1 <= 0 (ou seuil zéro)
      - mg     : |ax1| <= 5 mg
      - non-wear si run inactif >= 60 min
    """
    if mode == "counts":
        inactive = (ax1 <= ZERO_THRESH_COUNTS)
    elif mode == "mg":
        inactive = (np.abs(ax1) <= ZERO_THRESH_MG)
    else:
        raise ValueError("mode doit être 'counts' ou 'mg'.")

    starts, lengths, values = _rle(inactive)
    nonwear = np.zeros(ax1.size, dtype=bool)
    for s, L, v in zip(starts, lengths, values):
        if v == 1 and L >= NONWEAR_MIN_LEN_60:
            nonwear[s:s+L] = True
    return nonwear

def non_wear_60_tolerant(ax1: np.ndarray, mode: str) -> np.ndarray:
    """
    60 min avec tolérance:
      1) inactivité stricte (counts<=0 ou |mg|<=5)
      2) comble runs ACTIFS courts (<=2 min) s'ils sont:
         - encadrés d'inactivité stricte
         - et d'amplitude faible (<=100 counts ou <=50 mg)
      3) non-wear si run inactif >= 60 min
    """
    if mode == "counts":
        inactive = (ax1 <= ZERO_THRESH_COUNTS)
        spike_thresh = SPIKE_THRESH_COUNTS
    elif mode == "mg":
        inactive = (np.abs(ax1) <= ZERO_THRESH_MG)
        spike_thresh = SPIKE_THRESH_MG
    else:
        raise ValueError("mode doit être 'counts' ou 'mg'.")

    n = ax1.size
    if n == 0:
        return np.zeros(0, dtype=bool)

    starts, lengths, values = _rle(inactive)
    inactive_filled = inactive.copy()

    for i in range(1, len(values) - 1):
        if values[i] == 0 and lengths[i] <= SPIKE_TOLERANCE_MAX:
            if values[i-1] == 1 and values[i+1] == 1:
                s = starts[i]; e = s + lengths[i]
                if np.nanmax(np.abs(ax1[s:e])) <= spike_thresh:
                    inactive_filled[s:e] = True

    s2, l2, v2 = _rle(inactive_filled)
    nonwear = np.zeros(n, dtype=bool)
    for s, L, v in zip(s2, l2, v2):
        if v == 1 and L >= NONWEAR_MIN_LEN_60:
            nonwear[s:s+L] = True
    return nonwear

def compute_nonwear(ax1: np.ndarray, mode: str, algo: str) -> np.ndarray:
    if algo == "choi90":
        return non_wear_choi90(ax1, mode)
    elif algo == "strict60":
        return non_wear_60_strict(ax1, mode)
    elif algo == "tolerant60":
        return non_wear_60_tolerant(ax1, mode)
    else:
        raise ValueError("NONWEAR_ALGO inconnu (choisir 'choi90', 'strict60', 'tolerant60').")

# =========================
# INTENSITÉS
# =========================

def classify_intensity(ax1: np.ndarray, mode: str) -> np.ndarray:
    """
    Codes:
        0 = non-wear (sera posé à part), 1 = sédentaire, 2 = légère, 3 = modérée, 4 = intense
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
    return (cls + 1).astype(np.uint8)  # 1..4

def intensity_thresholds(mode: str):
    """Retourne la liste des seuils (pour affichage)."""
    if mode == "counts":
        return [CUTPOINTS_COUNTS["sedentary_max"],
                CUTPOINTS_COUNTS["light_max"],
                CUTPOINTS_COUNTS["moderate_max"],
                CUTPOINTS_COUNTS["vigorous_min"]]
    else:
        return [CUTPOINTS_MG["sedentary_max"],
                CUTPOINTS_MG["light_max"],
                CUTPOINTS_MG["moderate_max"],
                CUTPOINTS_MG["vigorous_min"]]

def intensity_color(code: int) -> str:
    """
    Palette simple:
      0=non-wear: gray
      1=sed:      #bdbdbd
      2=light:    #8bc34a
      3=moderate: #ff9800
      4=vigorous: #e53935
    """
    return {0: "gray", 1: "#bdbdbd", 2: "#8bc34a", 3: "#ff9800", 4: "#e53935"}[code]

# =========================
# PLOTTING (DEBUG)
# =========================

def plot_debug_day(day_df: pd.DataFrame,
                   intens_codes: np.ndarray,
                   nonwear_mask: np.ndarray,
                   mode: str,
                   file_label: str,
                   out_dir: str):
    """
    Figure par jour:
      - trace Axis1 (line)
      - bandes colorées par période d'intensité (0..4)
      - hachures/grisé pour non-wear
      - lignes horizontales aux seuils
    """
    os.makedirs(out_dir, exist_ok=True)
    t = pd.to_datetime(day_df["dt"])
    y = day_df["axis1"].astype(float).to_numpy()
    codes = intens_codes.copy()
    codes[nonwear_mask] = 0  # 0 = non-wear

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(t, y, linewidth=1.0, label="Axis1")

    # Périodes d'intensité (bandes)
    # On parcourt les runs de codes pour limiter les patches
    starts, lengths, values = _rle(codes != -999)  # dummy RLE pour itérer positions
    # Mieux: RLE direct sur 'codes' en compressant runs égaux
    c = codes
    idx = np.flatnonzero(np.r_[True, c[1:] != c[:-1], True])
    run_starts = idx[:-1]
    run_ends   = idx[1:]
    run_vals   = c[run_starts]

    used_labels = set()
    for rs, re, val in zip(run_starts, run_ends, run_vals):
        start_t = t.iloc[rs]
        end_t   = t.iloc[re-1]  # dernier point inclus
        color   = intensity_color(int(val))
        label   = {0: "non-wear", 1: "sédentaire", 2: "légère", 3: "modérée", 4: "intense"}[int(val)]
        # bandes semi-transparentes
        if val == 0:
            ax.axvspan(start_t, end_t, color="gray", alpha=0.20)
        else:
            if label not in used_labels:
                ax.axvspan(start_t, end_t, color=color, alpha=0.12, label=label)
                used_labels.add(label)
            else:
                ax.axvspan(start_t, end_t, color=color, alpha=0.12)

    # Seuils
    ths = intensity_thresholds(mode)
    # ths: [sed_max, light_max, mod_max, vig_min]
    names = ["sed_max", "light_max", "mod_max", "vig_min"]
    for th, nm in zip(ths, names):
        ax.axhline(th, linestyle="--", linewidth=1.0, color="k")
        ax.text(t.iloc[0], th, f" {nm}={th:g}", va="bottom", ha="left", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.7))

    # Mise en forme
    ax.set_title(f"{file_label} — {pd.to_datetime(day_df['date'].iloc[0]).date()} (07:00–23:00)")
    ax.set_ylabel("Axis1 (counts/min)" if mode == "counts" else "Axis1 (mg)")
    ax.set_xlabel("Heure")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.grid(True, linewidth=0.4, alpha=0.4)

    # Légende (uniquement une occurrence par classe)
    handles, labels = ax.get_legend_handles_labels()
    # Ajouter "Axis1" si pas déjà présent
    if "Axis1" not in labels:
        ax.plot([], [], color="C0", label="Axis1")
    ax.legend(loc="upper right", ncol=2, framealpha=0.9)

    # Sauvegarde
    day = str(pd.to_datetime(day_df["date"].iloc[0]).date())
    safe_label = os.path.splitext(os.path.basename(file_label))[0]
    out_path = os.path.join(out_dir, f"{safe_label}_{day}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

# =========================
# PIPELINE FICHIER
# =========================

def process_one_csv(path_csv: str, debug_budget: list[int]) -> pd.DataFrame:
    """
    Traite un CSV : non-wear (algo choisi), 07-23h, intensités, export Parquet, résumé par jour.
    Retourne un DataFrame résumé (une ligne par jour).
    debug_budget : liste [compteur] partagée (mutable) pour limiter le nombre de figures.
    """
    df = pd.read_csv(path_csv, sep=",", encoding="utf-8", low_memory=False)
    df = _standardize_columns(df)

    ax1_col = _find_first_col(df, CANDIDATE_AXIS1_COLS)
    if ax1_col is None:
        raise ValueError(f"[{os.path.basename(path_csv)}] Colonne 'axis1' introuvable.")
    df[ax1_col] = pd.to_numeric(df[ax1_col], errors="coerce").astype("float32")

    dt = _build_datetime(df)
    if dt.isna().any():
        mask_ok = ~dt.isna()
        df = df.loc[mask_ok].copy()
        dt = dt.loc[mask_ok]

    df["dt"] = dt.dt.tz_localize(None)

    # Fenêtre 07:00 → 23:00
    tt = df["dt"].dt.time
    keep = (tt >= KEEP_START) & (tt <= KEEP_END)
    df = df.loc[keep, ["dt", ax1_col]].copy()
    if df.empty:
        return pd.DataFrame(columns=[
            "file", "date", "minutes_total_7_23", "minutes_nonwear", "minutes_valid",
            "sedentary_min", "light_min", "moderate_min", "vigorous_min"
        ])

    df["date"] = df["dt"].dt.date

    summaries = []
    parquet_rows = []

    for day, d in df.groupby("date", sort=True):
        ax1 = d[ax1_col].to_numpy(dtype=np.float32, copy=False)

        # Non-wear (selon algo choisi)
        nw = compute_nonwear(ax1, MODE, NONWEAR_ALGO)

        # Intensité brute (1..4), puis application non-wear (0)
        intens = classify_intensity(ax1, MODE)
        intens[nw] = 0

        # Comptages vectorisés via bincount
        counts = np.bincount(intens, minlength=5)
        nonwear_min = int(counts[0])
        sedentary   = int(counts[1])
        light       = int(counts[2])
        moderate    = int(counts[3])
        vigorous    = int(counts[4])

        total = len(d)
        valid = total - nonwear_min

        summaries.append({
            "file": os.path.basename(path_csv),
            "date": pd.to_datetime(str(day)).date(),
            "minutes_total_7_23": total,
            "minutes_nonwear": nonwear_min,
            "minutes_valid": valid,
            "sedentary_min": sedentary,
            "light_min": light,
            "moderate_min": moderate,
            "vigorous_min": vigorous,
        })

        # Sortie par minute (Parquet) utile au débogage
        parquet_rows.append(pd.DataFrame({
            "dt": d["dt"].to_numpy(),
            "date": np.array([day] * total, dtype="datetime64[D]"),
            "axis1": ax1,
            "nonwear": nw,
            "intensity_code": intens.astype(np.uint8),
        }))

        # DEBUG: figure par jour (limité par DEBUG_MAX_PLOTS global)
        if DEBUG and debug_budget[0] < DEBUG_MAX_PLOTS:
            d_plot = d.copy()
            d_plot["axis1"] = ax1  # pour cohérence de nom
            d_plot["date"] = day
            plot_debug_day(d_plot, intens, nw, MODE, os.path.basename(path_csv), DEBUG_DIR)
            debug_budget[0] += 1

    per_minute = pd.concat(parquet_rows, ignore_index=True)
    os.makedirs(PARQUET_DIR, exist_ok=True)
    outpq = os.path.join(PARQUET_DIR, os.path.splitext(os.path.basename(path_csv))[0] + ".parquet")
    per_minute.to_parquet(outpq, index=False)

    return pd.DataFrame(summaries)

# =========================
# MAIN (parallèle)
# =========================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if DEBUG:
        os.makedirs(DEBUG_DIR, exist_ok=True)

    csvs = sorted(glob.glob(os.path.join(INPUT_DIR, "*.csv")))
    if not csvs:
        raise SystemExit(f"Aucun CSV trouvé dans {INPUT_DIR}")

    # Compteur partagé pour limiter le nb de plots debug
    debug_budget = [0]

    # Traitement parallèle
    results = Parallel(n_jobs=N_JOBS, prefer="processes", verbose=10)(
        delayed(process_one_csv)(p, debug_budget) for p in csvs
    )

    # Résumé agrégé
    daily = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
    daily = daily.sort_values(["file", "date"]).reset_index(drop=True)

    # Sauvegardes
    daily_out_csv = os.path.join(OUTPUT_DIR, "daily_summary.csv")
    daily_out_pq  = os.path.join(OUTPUT_DIR, "daily_summary.parquet")
    daily.to_csv(daily_out_csv, index=False)
    daily.to_parquet(daily_out_pq, index=False)

    # Agrégat global par date
    if not daily.empty:
        agg = (daily.groupby("date", as_index=False)
                     .agg({ "minutes_total_7_23":"sum",
                            "minutes_nonwear":"sum",
                            "minutes_valid":"sum",
                            "sedentary_min":"sum",
                            "light_min":"sum",
                            "moderate_min":"sum",
                            "vigorous_min":"sum"}))
        agg_out_csv = os.path.join(OUTPUT_DIR, "daily_summary_all_files.csv")
        agg_out_pq  = os.path.join(OUTPUT_DIR, "daily_summary_all_files.parquet")
        agg.to_csv(agg_out_csv, index=False)
        agg.to_parquet(agg_out_pq, index=False)

    print(f"OK. Résumés dans {OUTPUT_DIR} ; minutes par minute (binaire) dans {PARQUET_DIR}")
    if DEBUG:
        print(f"Figures DEBUG (max {DEBUG_MAX_PLOTS}) dans {DEBUG_DIR}")

if __name__ == "__main__":
    main()