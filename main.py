#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ActiGraph-like CSV → Non-wear + Intensités (vectorisé + parallèle)
------------------------------------------------------------------
Points clés
- Lecture robuste (détection entête + séparateur ',', ';', '\t', guillemets, alias colonnes)
- Schémas temporels acceptés : 'Timestamp' unique ou couple 'Date'+'Time' (alias multilingues)
- Détection non-wear :
    * "choi90"     : >=90 min d'inactivité, tolère petits spikes (<=2 min) si flancs >=30 min
    * "strict60"   : >=60 min strictes d'inactivité (Troiano "zeros" strict)
    * "tolerant60" : >=60 min avec tolérance spikes (<=2 min) faibles → NHANES (Troiano 2007)
- Intensités (par minute) :
    MODE="counts" (Freedson 60 s) : 0–99 séd., 100–2019 légère, 2020–5998 mod., ≥5999 intense
    MODE="mg"     : seuils proxy 1-axe (adapter selon protocole/capteur)
- Fenêtre 07:00→23:00
- Sorties : Parquet par fichier (lecture très rapide), résumés CSV/Parquet, figures debug

Dépendances : pandas numpy pyarrow joblib matplotlib
"""

from __future__ import annotations
import os, re, csv, glob, math
import numpy as np
import pandas as pd
from datetime import time
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# =========================
# CONFIG UTILISATEUR
# =========================
INPUT_DIR   = "data_csv"           # dossier contenant les .csv
OUTPUT_DIR  = "out_accel"
PARQUET_DIR = os.path.join(OUTPUT_DIR, "parquet_data")
DEBUG_DIR   = os.path.join(OUTPUT_DIR, "debug_plots")

# Parallélisation
N_JOBS = max(1, os.cpu_count() - 1)

# Intensités
# NOTE: si vos fichiers contiennent 'Vector Magnitude' plutôt que Axis1,
# adaptez les seuils (p.ex. Sasaki) ou remappez vers 'axis1' en connaissance de cause.
MODE = "counts"  # "counts" (Freedson) ou "mg"

CUTPOINTS_COUNTS = dict(
    sedentary_max=99,
    light_max=2019,
    moderate_max=5998,
    vigorous_min=5999
)
CUTPOINTS_MG = dict(
    sedentary_max=50.0,
    light_max=100.0,
    moderate_max=400.0,
    vigorous_min=400.0
)

# Non-wear (valeurs en minutes → converties en #échantillons selon l'epoch)
NONWEAR_ALGO = "tolerant60"  # "choi90" | "strict60" | "tolerant60" (NHANES)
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

# DEBUG plots
DEBUG = True
DEBUG_MAX_PLOTS = 6
VERBOSE_INFO = False  # passe à True pour logguer l'entête détectée par fichier

# =========================
# ALIAS & REGEX POUR LECTURE ROBUSTE
# =========================
AXIS1_ALIASES = [
    "axis1", "axis_1", "axis 1", "axis1_count", "axis_1_count",
    "activity", "activity_count", "counts", "count",
    "vector_magnitude", "vm"
]
DATE_ALIASES = ["date", "jour", "datum", "fecha", "data"]
TIME_ALIASES = ["time", "heure", "zeit", "hora", "ora"]
TS_ALIASES   = [
    "timestamp", "datetime", "date_time", "date/time", "time_stamp",
    "datetime_local", "datetime_utc", "start_time", "date_and_time", "date time"
]

DATE_VAL_RE = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}")
TIME_VAL_RE = re.compile(r"\d{1,2}:\d{2}(:\d{2})?")

_EPOCH_RE = re.compile(r"Epoch\s*Period.*?(\d{2}):(\d{2}):(\d{2})", re.IGNORECASE)

def detect_epoch_seconds(path: str, header_idx: int) -> int:
    """Détecte l'epoch (HH:MM:SS) dans les lignes AVANT l'entête, fallback 60 s."""
    epoch_s = 60
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for i, line in enumerate(f):
            if i >= header_idx:
                break
            m = _EPOCH_RE.search(line)
            if m:
                h, mi, s = map(int, m.groups())
                epoch_s = h*3600 + mi*60 + s
                break
    return max(1, epoch_s)

# =========================
# HEURISTIQUES TEMPORELLES & AXIS1
# =========================
def _guess_timestamp_col(df: pd.DataFrame) -> str | None:
    # par nom
    for c in df.columns:
        lc = c.strip().lower().replace(" ", "_")
        if lc in TS_ALIASES:
            return c
    # sinon, tester le parsing
    for c in df.columns:
        s = df[c].astype(str).head(50)
        if s.isna().all():
            continue
        parsed = pd.to_datetime(s, errors="coerce", infer_datetime_format=True)
        if parsed.notna().mean() >= 0.8 and parsed.notna().sum() >= 5:
            return c
    return None

def _guess_date_time_cols(df: pd.DataFrame) -> tuple[str | None, str | None]:
    date_col = None; time_col = None
    for c in df.columns:
        lc = c.strip().lower().replace(" ", "_")
        if lc in DATE_ALIASES and date_col is None:
            date_col = c
        if lc in TIME_ALIASES and time_col is None:
            time_col = c
    # si non trouvés, détecter par motif de valeurs
    if date_col is None:
        for c in df.columns:
            s = df[c].astype(str).head(50)
            if s.apply(lambda x: bool(DATE_VAL_RE.search(x))).mean() >= 0.8:
                date_col = c; break
    if time_col is None:
        for c in df.columns:
            s = df[c].astype(str).head(50)
            if s.apply(lambda x: bool(TIME_VAL_RE.search(x))).mean() >= 0.8:
                time_col = c; break
    return date_col, time_col

def _build_dt(df: pd.DataFrame, date_col: str | None, time_col: str | None, ts_col: str | None) -> pd.Series:
    """Construit la série datetime (essais de formats rapides puis fallback heuristique)."""
    if ts_col is not None:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S"):
            dt = pd.to_datetime(df[ts_col].astype(str), format=fmt, errors="ignore")
            if dt.dtype.kind == 'M' and dt.notna().any():
                return dt
        return pd.to_datetime(df[ts_col].astype(str), errors="coerce", infer_datetime_format=True)

    if date_col is not None and time_col is not None:
        cat = (df[date_col].astype(str) + " " + df[time_col].astype(str))
        for fmt in ("%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S"):
            dt = pd.to_datetime(cat, format=fmt, errors="ignore")
            if dt.dtype.kind == 'M' and dt.notna().any():
                return dt
        return pd.to_datetime(cat, errors="coerce", infer_datetime_format=True)

    return pd.Series(pd.NaT, index=df.index)

def _find_axis1_col(df: pd.DataFrame) -> str | None:
    # par nom/alias
    for c in df.columns:
        lc = c.strip().lower()
        if lc in AXIS1_ALIASES or lc.replace(" ", "_") in AXIS1_ALIASES:
            return c
    # fallback : colonne la plus "counts-like"
    best_c, best_score = None, -1
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().sum() == 0:
            continue
        nonneg = (s.dropna() >= 0).mean()
        frac_int = ((s.dropna() % 1 == 0).mean()) if s.dropna().size > 0 else 0
        score = 0.6*nonneg + 0.4*frac_int
        if score > best_score:
            best_score, best_c = score, c
    return best_c if best_score >= 0.8 else None

# =========================
# LECTURE ROBUSTE D'UN CSV
# =========================
def read_actigraph_datatable(path: str, max_scan_lines: int = 200) -> tuple[pd.DataFrame, int]:
    """
    Essaie chaque ligne 0..max_scan_lines comme entête avec délimiteurs [',',';','\\t'].
    Valide qu'on sait construire 'dt' et trouver 'axis1'. Retourne df[['dt','axis1']], epoch_seconds.
    """
    # pré-lecture pour détection d'epoch et de header
    lines_head = []
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for i, line in enumerate(f):
            if i > max_scan_lines: break
            lines_head.append(line.rstrip("\n"))

    for header_idx in range(min(len(lines_head), max_scan_lines+1)):
        for delim in [',', ';', '\t']:
            try:
                samp = pd.read_csv(
                    path, skiprows=header_idx, header=0, delimiter=delim,
                    nrows=5, quoting=csv.QUOTE_MINIMAL, engine="python"
                )
            except Exception:
                continue
            if samp.shape[1] < 2:
                continue
            samp.columns = [c.strip() for c in samp.columns]

            ts_col = _guess_timestamp_col(samp)
            d_col, t_col = _guess_date_time_cols(samp)
            if ts_col is None and (d_col is None or t_col is None):
                continue

            ax_col = _find_axis1_col(samp)
            if ax_col is None:
                continue

            # lecture complète avec ce header/delim
            df = pd.read_csv(
                path, skiprows=header_idx, header=0, delimiter=delim,
                quoting=csv.QUOTE_MINIMAL, engine="python", low_memory=False
            )
            df.columns = [c.strip() for c in df.columns]

            dt = _build_dt(df, d_col, t_col, ts_col)
            keep = dt.notna()
            if keep.sum() == 0:
                continue

            axis1 = pd.to_numeric(df.loc[keep, ax_col], errors="coerce").astype("float32")

            out = pd.DataFrame({
                "dt": dt.loc[keep].astype("datetime64[ns]").values,
                "axis1": axis1.values
            })

            epoch_s = detect_epoch_seconds(path, header_idx)

            if VERBOSE_INFO:
                print(f"[INFO] {os.path.basename(path)} -> header@{header_idx}, delim='{delim}', "
                      f"ts_col={ts_col}, date_col={d_col}, time_col={t_col}, axis_col='{ax_col}', epoch={epoch_s}s")

            return out, epoch_s

    raise ValueError(
        f"Entête/format non reconnu dans {os.path.basename(path)} "
        f"(aucune combinaison header+délimiteur n'a permis de trouver datetime et axis1)."
    )

# =========================
# OUTILS DÉTECTION NON-WEAR
# =========================
def _rle(a: np.ndarray):
    """Run-Length Encoding → (starts, lengths, values)."""
    a = np.asarray(a)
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

    # tolérance spikes actifs courts si flanqués de longues phases inactives
    for i in range(1, len(values) - 1):
        if values[i] == 0 and lengths[i] <= spike_tol_samp:
            if values[i-1] == 1 and values[i+1] == 1:
                if lengths[i-1] >= flank_samp and lengths[i+1] >= flank_samp:
                    s, e = starts[i], starts[i] + lengths[i]
                    inactive_filled[s:e] = True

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
    """Convertit minutes → échantillons selon epoch, puis applique l'algo choisi."""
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
# INTENSITÉS & PLOTTING
# =========================
def classify_intensity(ax1: np.ndarray, mode: str) -> np.ndarray:
    """
    Codes :
        0 = non-wear (posé ensuite), 1 = sédentaire, 2 = légère, 3 = modérée, 4 = intense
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
    return {0: "gray", 1: "#bdbdbd", 2: "#8bc34a", 3: "#ff9800", 4: "#e53935"}[code]

def plot_debug_day(day_df: pd.DataFrame,
                   intens_codes: np.ndarray,
                   nonwear_mask: np.ndarray,
                   mode: str,
                   file_label: str,
                   out_dir: str):
    """Figure par jour : courbe Axis1, seuils, bandes d'intensité colorées, non-wear grisé."""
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
# PIPELINE POUR UN FICHIER
# =========================
def process_one_csv(path_csv: str, debug_budget: list[int]) -> pd.DataFrame:
    try:
        df, epoch_s = read_actigraph_datatable(path_csv)
    except Exception as e:
        print(f"[WARN] {os.path.basename(path_csv)} ignoré : {e}")
        return pd.DataFrame(columns=[
            "file", "date", "minutes_total_7_23", "minutes_nonwear", "minutes_valid",
            "sedentary_min", "light_min", "moderate_min", "vigorous_min"
        ])

    # Fenêtre 07:00 → 23:00
    tt = df["dt"].dt.time
    keep = (tt >= KEEP_START) & (tt <= KEEP_END)
    df = df.loc[keep, ["dt", "axis1"]].copy()
    if df.empty:
        return pd.DataFrame(columns=[
            "file", "date", "minutes_total_7_23", "minutes_nonwear", "minutes_valid",
            "sedentary_min", "light_min", "moderate_min", "vigorous_min"
        ])

    df["date"] = df["dt"].dt.date
    summaries = []
    parquet_rows = []

    for day, d in df.groupby("date", sort=True):
        ax1 = d["axis1"].to_numpy(dtype=np.float32, copy=False)

        # Non-wear (converti selon epoch)
        nw = compute_nonwear(ax1, MODE, NONWEAR_ALGO, epoch_s)

        # Intensité puis application non-wear
        intens = classify_intensity(ax1, MODE)
        intens[nw] = 0  # 0 = non-wear

        counts = np.bincount(intens, minlength=5)
        nonwear_min = int(counts[0]); sedentary=int(counts[1])
        light=int(counts[2]); moderate=int(counts[3]); vigorous=int(counts[4])

        total = len(d); valid = total - nonwear_min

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

        parquet_rows.append(pd.DataFrame({
            "dt": d["dt"].to_numpy(),
            "date": np.array([day]*total, dtype="datetime64[D]"),
            "axis1": ax1,
            "nonwear": nw,
            "intensity_code": intens.astype(np.uint8),
        }))

        # DEBUG : figure (limite globale)
        if DEBUG and debug_budget[0] < DEBUG_MAX_PLOTS:
            d_plot = d.copy(); d_plot["date"] = day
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
    if DEBUG: os.makedirs(DEBUG_DIR, exist_ok=True)

    csvs = sorted(glob.glob(os.path.join(INPUT_DIR, "*.csv")))
    if not csvs:
        raise SystemExit(f"Aucun CSV trouvé dans {INPUT_DIR}")

    debug_budget = [0]  # compteur partagé pour limiter les figures

    results = Parallel(n_jobs=N_JOBS, prefer="processes", verbose=10)(
        delayed(process_one_csv)(p, debug_budget) for p in csvs
    )

    daily = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
    if daily.empty:
        print("Aucun résumé produit (tous fichiers ignorés ?).")
        return

    daily = daily.sort_values(["file", "date"]).reset_index(drop=True)

    daily_out_csv = os.path.join(OUTPUT_DIR, "daily_summary.csv")
    daily_out_pq  = os.path.join(OUTPUT_DIR, "daily_summary.parquet")
    daily.to_csv(daily_out_csv, index=False); daily.to_parquet(daily_out_pq, index=False)

    # Agrégat global (toutes sources confondues)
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