#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ActiGraph DataTable → Non-wear + Intensités (vectorisé + parallèle)
-------------------------------------------------------------------
- Auto-détection entête "Date, Time, Axis1, ...", parsing datetime (YYYY-MM-DD HH:MM:SS)
- Lecture Epoch dans l’entête ; conversion des longueurs (min) → échantillons
- Non-wear algos:
    * "choi90"     : >=90 min d'inactivité, tolère spikes (<=2 min) si encadrées (>=30 min)
    * "strict60"   : >=60 min strictes d'inactivité (Troiano zeros)
    * "tolerant60" : >=60 min avec tolérance de spikes (<=2 min) faibles
  Implémentations vectorisées via RLE.
- Intensités (par minute):
    MODE="counts" (Freedson 60s: SED 0–99, L 100–2019, M 2020–5998, V ≥5999)
    MODE="mg"     (proxy 1-axe par défaut ; seuils à ajuster)
- Fenêtre 07:00→23:00
- Exports: Parquet par fichier, résumés CSV/Parquet, figures DEBUG

DÉPENDANCES: pandas numpy pyarrow joblib matplotlib
"""

from __future__ import annotations
import os, re, glob, math
import numpy as np
import pandas as pd
from datetime import time
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# =========================
# CONFIG
# =========================
INPUT_DIR   = "data_csv"           # dossier de tes .csv ActiGraph
OUTPUT_DIR  = "out_accel"
PARQUET_DIR = os.path.join(OUTPUT_DIR, "parquet_data")
DEBUG_DIR   = os.path.join(OUTPUT_DIR, "debug_plots")

N_JOBS = max(1, os.cpu_count() - 1)

# Intensités
MODE = "counts"  # "counts" (Freedson) ou "mg"

CUTPOINTS_COUNTS = dict(sedentary_max=99, light_max=2019, moderate_max=5998, vigorous_min=5999)
CUTPOINTS_MG     = dict(sedentary_max=50.0, light_max=100.0, moderate_max=400.0, vigorous_min=400.0)

# Non-wear (min → seront converties en #échantillons selon epoch)
NONWEAR_ALGO = "tolerant60"  # "choi90" | "strict60" | "tolerant60"
CHOI_MIN_LEN_MIN   = 90
CHOI_SPIKE_TOL_MIN = 2
CHOI_FLANK_MIN     = 30
NW60_MIN_LEN_MIN   = 60
NW60_SPIKE_TOL_MIN = 2

# Seuils "zéro" et "spike faible"
ZERO_THRESH_COUNTS = 0.0
ZERO_THRESH_MG     = 5.0
SPIKE_THRESH_COUNTS = 100.0
SPIKE_THRESH_MG     = 50.0

# Fenêtre journalière
KEEP_START = time(7, 0)
KEEP_END   = time(23, 0)

# DEBUG
DEBUG = True
DEBUG_MAX_PLOTS = 6

# =========================
# UTILITAIRES LECTURE ACTIGRAPH
# =========================
import csv, re

# Remplace ceci : HEADER_RE + detect_header_index + read_actigraph_datatable
# par ce bloc complet :

def detect_header_and_delim(path: str, max_lines: int = 200):
    """
    Scanne les premières lignes pour trouver la ligne d'entête et le délimiteur.
    Accepte: ',', ';', '\t' et guillemets. Variantes: ['Date','Time',...] ou ['Timestamp',...].
    Retour: (header_idx, delimiter, has_timestamp, columns_lower_stripped)
    """
    delims = [',', ';', '\t']
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = []
        for i, line in enumerate(f):
            if i >= max_lines:
                break
            lines.append(line.rstrip('\n'))

    for i, line in enumerate(lines):
        for d in delims:
            try:
                row = next(csv.reader([line], delimiter=d))
            except Exception:
                continue
            cols = [c.strip().strip('"').strip("'").lower().replace(" ", "_") for c in row]
            if not cols:
                continue
            has_axis1 = any(c in ("axis1", "axis_1", "axis1_count", "axis_1_count") for c in cols)
            has_dt    = ("date" in cols and "time" in cols) or ("timestamp" in cols) or ("jour" in cols and "heure" in cols)
            if has_axis1 and has_dt:
                return i, d, ("timestamp" in cols), cols
    return None, None, False, []

_EPOCH_RE = re.compile(r'Epoch\s*Period.*?(\d{2}):(\d{2}):(\d{2})', re.IGNORECASE)

def detect_epoch_seconds(path: str, header_idx: int) -> int:
    epoch_s = 60  # fallback
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for i, line in enumerate(f):
            if i >= header_idx:
                break
            m = _EPOCH_RE.search(line)
            if m:
                h, mi, s = map(int, m.groups()); epoch_s = h*3600 + mi*60 + s; break
    return max(1, epoch_s)

def _parse_datetime_two_cols(date_s: pd.Series, time_s: pd.Series) -> pd.Series:
    # Essais rapides (formats les plus fréquents), puis fallback
    candidates = ["%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S"]
    dt = None
    for fmt in candidates:
        dt = pd.to_datetime(date_s.astype(str) + " " + time_s.astype(str), format=fmt, errors="coerce")
        if dt.notna().any() and dt.isna().mean() < 0.5:
            return dt
    # Fallback heuristique (lent mais robuste)
    return pd.to_datetime(date_s.astype(str) + " " + time_s.astype(str), errors="coerce", infer_datetime_format=True)

def _parse_datetime_one_col(ts_s: pd.Series) -> pd.Series:
    candidates = ["%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S"]
    dt = None
    for fmt in candidates:
        dt = pd.to_datetime(ts_s.astype(str), format=fmt, errors="coerce")
        if dt.notna().any() and dt.isna().mean() < 0.5:
            return dt
    return pd.to_datetime(ts_s.astype(str), errors="coerce", infer_datetime_format=True)

def read_actigraph_datatable(path: str) -> tuple[pd.DataFrame, int]:
    """
    Lecture robuste de CSV ActiGraph-like :
    - détecte header + délimiteur
    - gère 'Date'+'Time' ou 'Timestamp'
    - renomme 'axis_1' → 'axis1'
    Retour: df[['dt','axis1']], epoch_seconds
    """
    hidx, delim, has_ts, cols = detect_header_and_delim(path)
    if hidx is None:
        raise ValueError(f"Entête compatible introuvable dans {os.path.basename(path)} "
                         f"(attendu Date+Time ou Timestamp + Axis1 ; délimiteurs , ; \\t).")

    epoch_seconds = detect_epoch_seconds(path, hidx)

    df = pd.read_csv(path, skiprows=hidx, header=0, delimiter=delim, quoting=csv.QUOTE_MINIMAL, engine="python")
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    # Normaliser noms courants
    ren = {}
    if "axis_1" in df.columns and "axis1" not in df.columns:
        ren["axis_1"] = "axis1"
    if "jour" in df.columns and "date" not in df.columns:
        ren["jour"] = "date"
    if "heure" in df.columns and "time" not in df.columns:
        ren["heure"] = "time"
    df.rename(columns=ren, inplace=True)

    # Trouver axis1
    axis1_col = None
    for cand in ("axis1", "axis_1", "axis1_count", "axis_1_count"):
        if cand in df.columns:
            axis1_col = cand; break
    if axis1_col is None:
        raise ValueError(f"'Axis1' introuvable dans {os.path.basename(path)} (colonnes: {list(df.columns)[:10]}...)")

    # Construire dt
    if has_ts or "timestamp" in df.columns:
        dt = _parse_datetime_one_col(df["timestamp"])
    else:
        if not (("date" in df.columns) and ("time" in df.columns)):
            raise ValueError(f"Colonnes 'Date'+'Time' ou 'Timestamp' manquantes dans {os.path.basename(path)}")
        dt = _parse_datetime_two_cols(df["date"], df["time"])

    keep = ~dt.isna()
    if not keep.any():
        raise ValueError(f"Impossible de parser les dates/temps dans {os.path.basename(path)}")

    out = pd.DataFrame({
        "dt": dt.loc[keep].values,
        "axis1": pd.to_numeric(df.loc[keep, axis1_col], errors="coerce").astype("float32").values
    })
    return out, epoch_seconds



# =========================
# RLE & NON-WEAR
# =========================
def _rle(bool_or_int_array: np.ndarray):
    """Run-Length Encoding → (starts, lengths, values)."""
    a = np.asarray(bool_or_int_array)
    if a.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=a.dtype)
    idx = np.flatnonzero(np.r_[True, a[1:] != a[:-1], True])
    lengths = np.diff(idx)
    starts = idx[:-1]
    values = a[starts]
    return starts, lengths, values

def _minutes_to_samples(minutes: float, epoch_seconds: int) -> int:
    return int(round((minutes * 60.0) / epoch_seconds))

def non_wear_choi(ax1: np.ndarray, mode: str,
                  min_len_samp: int, spike_tol_samp: int, flank_samp: int) -> np.ndarray:
    zero_thresh = ZERO_THRESH_COUNTS if mode == "counts" else ZERO_THRESH_MG
    inactive = (np.abs(ax1) <= zero_thresh)
    starts, lengths, values = _rle(inactive)
    inactive_filled = inactive.copy()

    # tolérance aux spikes actifs courts si bien encadrés
    for i in range(1, len(values) - 1):
        if values[i] == 0 and lengths[i] <= spike_tol_samp:
            if values[i-1] == 1 and values[i+1] == 1:
                if lengths[i-1] >= flank_samp and lengths[i+1] >= flank_samp:
                    s, e = starts[i], starts[i] + lengths[i]
                    inactive_filled[s:e] = True

    # non-wear = runs inactifs >= min_len
    s2, l2, v2 = _rle(inactive_filled)
    nonwear = np.zeros(ax1.size, dtype=bool)
    for s, L, v in zip(s2, l2, v2):
        if v == 1 and L >= min_len_samp:
            nonwear[s:s+L] = True
    return nonwear

def non_wear_strict(ax1: np.ndarray, mode: str, min_len_samp: int) -> np.ndarray:
    if mode == "counts":
        inactive = (ax1 <= ZERO_THRESH_COUNTS)
    elif mode == "mg":
        inactive = (np.abs(ax1) <= ZERO_THRESH_MG)
    else:
        raise ValueError("mode doit être 'counts' ou 'mg'.")
    s, L, v = _rle(inactive)
    nonwear = np.zeros(ax1.size, dtype=bool)
    for st, ln, val in zip(s, L, v):
        if val == 1 and ln >= min_len_samp:
            nonwear[st:st+ln] = True
    return nonwear

def non_wear_tolerant(ax1: np.ndarray, mode: str,
                      min_len_samp: int, spike_tol_samp: int) -> np.ndarray:
    if mode == "counts":
        inactive = (ax1 <= ZERO_THRESH_COUNTS)
        spike_thresh = SPIKE_THRESH_COUNTS
    elif mode == "mg":
        inactive = (np.abs(ax1) <= ZERO_THRESH_MG)
        spike_thresh = SPIKE_THRESH_MG
    else:
        raise ValueError("mode doit être 'counts' ou 'mg'.")

    starts, lengths, values = _rle(inactive)
    inactive_filled = inactive.copy()
    for i in range(1, len(values) - 1):
        if values[i] == 0 and lengths[i] <= spike_tol_samp:
            if values[i-1] == 1 and values[i+1] == 1:
                s, e = starts[i], starts[i] + lengths[i]
                if np.nanmax(np.abs(ax1[s:e])) <= spike_thresh:
                    inactive_filled[s:e] = True

    s2, l2, v2 = _rle(inactive_filled)
    nonwear = np.zeros(ax1.size, dtype=bool)
    for s, L, v in zip(s2, l2, v2):
        if v == 1 and L >= min_len_samp:
            nonwear[s:s+L] = True
    return nonwear

def compute_nonwear(ax1: np.ndarray, mode: str, algo: str, epoch_seconds: int) -> np.ndarray:
    """Convertit minutes → échantillons selon l’epoch, puis applique l’algo choisi."""
    if algo == "choi90":
        return non_wear_choi(
            ax1, mode,
            _minutes_to_samples(CHOI_MIN_LEN_MIN,   epoch_seconds),
            _minutes_to_samples(CHOI_SPIKE_TOL_MIN, epoch_seconds),
            _minutes_to_samples(CHOI_FLANK_MIN,     epoch_seconds),
        )
    elif algo == "strict60":
        return non_wear_strict(ax1, mode, _minutes_to_samples(NW60_MIN_LEN_MIN, epoch_seconds))
    elif algo == "tolerant60":
        return non_wear_tolerant(
            ax1, mode,
            _minutes_to_samples(NW60_MIN_LEN_MIN,   epoch_seconds),
            _minutes_to_samples(NW60_SPIKE_TOL_MIN, epoch_seconds),
        )
    else:
        raise ValueError("NONWEAR_ALGO inconnu (choisir 'choi90', 'strict60', 'tolerant60').")

# =========================
# INTENSITÉS & PLOT
# =========================
def classify_intensity(ax1: np.ndarray, mode: str) -> np.ndarray:
    """
    Code par minute:
        0 = non-wear (posé après coup)
        1 = sédentaire, 2 = légère, 3 = modérée, 4 = intense
    """
    if mode == "counts":
        bins = np.array([CUTPOINTS_COUNTS["sedentary_max"],
                         CUTPOINTS_COUNTS["light_max"],
                         CUTPOINTS_COUNTS["moderate_max"],
                         CUTPOINTS_COUNTS["vigorous_min"]], dtype=float)
        x = np.clip(ax1, 0, None)
    elif mode == "mg":
        bins = np.array([CUTPOINTS_MG["sedentary_max"],
                         CUTPOINTS_MG["light_max"],
                         CUTPOINTS_MG["moderate_max"],
                         CUTPOINTS_MG["vigorous_min"]], dtype=float)
        x = np.abs(ax1)
    else:
        raise ValueError("MODE inconnu.")
    cls = np.digitize(x, bins=bins, right=True).astype(np.uint8)  # 0..3
    return (cls + 1).astype(np.uint8)

def intensity_thresholds(mode: str):
    return ([CUTPOINTS_COUNTS["sedentary_max"], CUTPOINTS_COUNTS["light_max"],
             CUTPOINTS_COUNTS["moderate_max"], CUTPOINTS_COUNTS["vigorous_min"]]
            if mode == "counts"
            else [CUTPOINTS_MG["sedentary_max"], CUTPOINTS_MG["light_max"],
                  CUTPOINTS_MG["moderate_max"], CUTPOINTS_MG["vigorous_min"]])

def intensity_color(code: int) -> str:
    return {0: "gray", 1: "#bdbdbd", 2: "#8bc34a", 3: "#ff9800", 4: "#e53935"}[code]

def plot_debug_day(day_df: pd.DataFrame,
                   intens_codes: np.ndarray,
                   nonwear_mask: np.ndarray,
                   mode: str,
                   file_label: str,
                   out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    t = pd.to_datetime(day_df["dt"])
    y = day_df["axis1"].astype(float).to_numpy()
    codes = intens_codes.copy()
    codes[nonwear_mask] = 0  # 0 = non-wear

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(t, y, linewidth=1.0, label="Axis1")

    # runs de codes (0..4)
    c = codes
    idx = np.flatnonzero(np.r_[True, c[1:] != c[:-1], True])
    run_starts = idx[:-1]
    run_ends   = idx[1:]
    run_vals   = c[run_starts]
    used_labels = set()
    for rs, re, val in zip(run_starts, run_ends, run_vals):
        start_t = t.iloc[rs]
        end_t   = t.iloc[re-1]
        color   = intensity_color(int(val))
        label   = {0: "non-wear", 1: "sédentaire", 2: "légère", 3: "modérée", 4: "intense"}[int(val)]
        if val == 0:
            ax.axvspan(start_t, end_t, color="gray", alpha=0.20)
        else:
            if label not in used_labels:
                ax.axvspan(start_t, end_t, color=color, alpha=0.12, label=label); used_labels.add(label)
            else:
                ax.axvspan(start_t, end_t, color=color, alpha=0.12)

    # seuils
    ths = intensity_thresholds(mode)
    names = ["sed_max", "light_max", "mod_max", "vig_min"]
    for th, nm in zip(ths, names):
        ax.axhline(th, linestyle="--", linewidth=1.0, color="k")
        ax.text(t.iloc[0], th, f" {nm}={th:g}", va="bottom", ha="left", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.7))

    ax.set_title(f"{file_label} — {pd.to_datetime(day_df['date'].iloc[0]).date()} (07:00–23:00)")
    ax.set_ylabel("Axis1 (counts/min)" if mode == "counts" else "Axis1 (mg)")
    ax.set_xlabel("Heure")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.grid(True, linewidth=0.4, alpha=0.4)

    handles, labels = ax.get_legend_handles_labels()
    if "Axis1" not in labels:
        ax.plot([], [], color="C0", label="Axis1")
    ax.legend(loc="upper right", ncol=2, framealpha=0.9)

    day = str(pd.to_datetime(day_df["date"].iloc[0]).date())
    safe_label = os.path.splitext(os.path.basename(file_label))[0]
    out_path = os.path.join(out_dir, f"{safe_label}_{day}.png")
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close(fig)

# =========================
# PIPELINE FICHIER
# =========================
def process_one_csv(path_csv: str, debug_budget: list[int]) -> pd.DataFrame:
    try:
        df, epoch_s = read_actigraph_datatable(path_csv)
    except Exception as e:
        # Log propre + on n'arrête pas le parallélisme
        print(f"[WARN] {os.path.basename(path_csv)} ignoré : {e}")
        return pd.DataFrame(columns=[
            "file", "date", "minutes_total_7_23", "minutes_nonwear", "minutes_valid",
            "sedentary_min", "light_min", "moderate_min", "vigorous_min"
        ])

    # (… la suite de ta fonction inchangée …)

# =========================
# MAIN
# =========================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if DEBUG: os.makedirs(DEBUG_DIR, exist_ok=True)

    csvs = sorted(glob.glob(os.path.join(INPUT_DIR, "*.csv")))
    if not csvs:
        raise SystemExit(f"Aucun CSV trouvé dans {INPUT_DIR}")

    debug_budget = [0]
    results = Parallel(n_jobs=N_JOBS, prefer="processes", verbose=10)(
        delayed(process_one_csv)(p, debug_budget) for p in csvs
    )

    daily = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
    daily = daily.sort_values(["file", "date"]).reset_index(drop=True)

    daily_out_csv = os.path.join(OUTPUT_DIR, "daily_summary.csv")
    daily_out_pq  = os.path.join(OUTPUT_DIR, "daily_summary.parquet")
    daily.to_csv(daily_out_csv, index=False); daily.to_parquet(daily_out_pq, index=False)

    if not daily.empty:
        agg = (daily.groupby("date", as_index=False)
                     .agg({"minutes_total_7_23":"sum",
                           "minutes_nonwear":"sum",
                           "minutes_valid":"sum",
                           "sedentary_min":"sum",
                           "light_min":"sum",
                           "moderate_min":"sum",
                           "vigorous_min":"sum"}))
        agg_out_csv = os.path.join(OUTPUT_DIR, "daily_summary_all_files.csv")
        agg_out_pq  = os.path.join(OUTPUT_DIR, "daily_summary_all_files.parquet")
        agg.to_csv(agg_out_csv, index=False); agg.to_parquet(agg_out_pq, index=False)

    print(f"OK. Résumés dans {OUTPUT_DIR} ; données minute/minute (Parquet) dans {PARQUET_DIR}")
    if DEBUG:
        print(f"Figures DEBUG (max {DEBUG_MAX_PLOTS}) dans {DEBUG_DIR}")

if __name__ == "__main__":
    main()