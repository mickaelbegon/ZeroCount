from __future__ import annotations
import csv, re
import os
import pandas as pd
import numpy as np
from typing import Tuple, Optional, List

# ---------- alias & regex ----------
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
EPOCH_RE    = re.compile(r"Epoch\s*Period.*?(\d{2}):(\d{2}):(\d{2})", re.IGNORECASE)

def _normalize_name(c: str) -> str:
    c = c.strip().lower()
    # supprime parenthèses “(counts)” etc.
    c = re.sub(r"\(.*?\)", "", c)
    c = c.replace("-", "_").replace("/", "_").replace(" ", "_")
    c = re.sub(r"__+", "_", c)
    return c

def detect_epoch_seconds(path: str, header_idx: int) -> int:
    epoch_s = 60
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for i, line in enumerate(f):
            if i >= header_idx:
                break
            m = EPOCH_RE.search(line)
            if m:
                h, mi, s = map(int, m.groups())
                epoch_s = h*3600 + mi*60 + s
                break
    return max(1, epoch_s)

def _guess_timestamp_col(df: pd.DataFrame) -> Optional[str]:
    for c in df.columns:
        lc = _normalize_name(c)
        if lc in TS_ALIASES:
            return c
    # sinon, heuristique de parsing
    for c in df.columns:
        s = df[c].astype(str).head(50)
        parsed = pd.to_datetime(s, errors="coerce")
        if parsed.notna().mean() >= 0.8 and parsed.notna().sum() >= 5:
            return c
    return None

def _guess_date_time_cols(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    date_col = None; time_col = None
    for c in df.columns:
        lc = _normalize_name(c)
        if lc in DATE_ALIASES and date_col is None:
            date_col = c
        if lc in TIME_ALIASES and time_col is None:
            time_col = c
    # motif des valeurs si besoin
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

def _build_dt(df: pd.DataFrame, date_col: Optional[str], time_col: Optional[str], ts_col: Optional[str]) -> pd.Series:
    if ts_col is not None:
        # essais rapides, sinon heuristique
        for fmt in ("%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S"):
            dt = pd.to_datetime(df[ts_col].astype(str), format=fmt, errors="ignore")
            if dt.dtype.kind == 'M' and dt.notna().any():
                return dt
        return pd.to_datetime(df[ts_col].astype(str), errors="coerce")
    if date_col is not None and time_col is not None:
        cat = (df[date_col].astype(str) + " " + df[time_col].astype(str))
        for fmt in ("%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S"):
            dt = pd.to_datetime(cat, format=fmt, errors="ignore")
            if dt.dtype.kind == 'M' and dt.notna().any():
                return dt
        return pd.to_datetime(cat, errors="coerce")
    return pd.Series(pd.NaT, index=df.index)

def _find_axis1_col(df: pd.DataFrame) -> Optional[str]:
    # par nom
    for c in df.columns:
        lc = _normalize_name(c)
        if lc in AXIS1_ALIASES:
            return c
        # cas "axis 1 (counts)" → normalisé devient "axis_1"
        if lc.startswith("axis_1"):
            return c
    # fallback : colonne "counts-like"
    best_c, best_score = None, -1.0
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

def _sniff_delimiters(path: str) -> List[str]:
    # D’abord sniffer, puis ajouter des classiques
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        sample = f.read(8192)
    cand = []
    try:
        sniffed = csv.Sniffer().sniff(sample, delimiters=[',',';','\t'])
        if sniffed.delimiter not in cand:
            cand.append(sniffed.delimiter)
    except Exception:
        pass
    for d in [',',';','\t']:
        if d not in cand:
            cand.append(d)
    return cand

def _try_read_csv(path: str, skiprows: int, delimiter: str, nrows: Optional[int] = None) -> Optional[pd.DataFrame]:
    # IMPORTANT: pas de low_memory avec engine='python'
    try:
        return pd.read_csv(
            path, skiprows=skiprows, header=0, delimiter=delimiter,
            nrows=nrows, quoting=csv.QUOTE_MINIMAL, engine="python", on_bad_lines="skip"
        )
    except Exception:
        try:
            # 2e essai avec moteur par défaut (C) sans engine explicite
            return pd.read_csv(
                path, skiprows=skiprows, header=0, delimiter=delimiter,
                nrows=nrows, quoting=csv.QUOTE_MINIMAL, on_bad_lines="skip"
            )
        except Exception:
            return None

def _try_read_no_header(path: str, delimiter: str, nrows: Optional[int] = None) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(
            path, header=None, delimiter=delimiter, nrows=nrows,
            engine="python", quoting=csv.QUOTE_MINIMAL, on_bad_lines="skip"
        )
    except Exception:
        try:
            return pd.read_csv(
                path, header=None, delimiter=delimiter, nrows=nrows,
                quoting=csv.QUOTE_MINIMAL, on_bad_lines="skip"
            )
        except Exception:
            return None

def read_actigraph_datatable(path: str, max_scan_lines: int = 200, verbose_info: bool = False) -> tuple[pd.DataFrame, int]:
    """
    Essaie chaque ligne 0..max_scan_lines comme entête avec délimiteurs sniffés.
    Si rien ne marche, fallback sans entête (header=None) + détection par contenu.
    Retourne (df[['dt','axis1']], epoch_seconds).
    """
    # pré-lecture pour epoch et entête
    lines_head = []
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for i, line in enumerate(f):
            if i > max_scan_lines: break
            lines_head.append(line.rstrip("\n"))

    delims = _sniff_delimiters(path)

    # 1) boucle entête + délimiteur
    for header_idx in range(min(len(lines_head), max_scan_lines+1)):
        for delim in delims:
            samp = _try_read_csv(path, header_idx, delim, nrows=5)
            if samp is None or samp.shape[1] < 2:
                continue
            samp.columns = [c.strip() for c in samp.columns]

            ts_col = _guess_timestamp_col(samp)
            d_col, t_col = _guess_date_time_cols(samp)
            if ts_col is None and (d_col is None or t_col is None):
                continue

            ax_col = _find_axis1_col(samp)
            if ax_col is None:
                continue

            df = _try_read_csv(path, header_idx, delim, nrows=None)
            if df is None or df.shape[1] < 2:
                continue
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

            if verbose_info:
                print(f"[INFO] {os.path.basename(path)} -> header@{header_idx}, delim='{delim}', "
                      f"ts_col={ts_col}, date_col={d_col}, time_col={t_col}, axis_col='{ax_col}', epoch={epoch_s}s")
            return out, epoch_s

    # 2) fallback SANS ENTÊTE (données brutes)
    for delim in delims:
        samp = _try_read_no_header(path, delim, nrows=50)
        if samp is None or samp.shape[1] < 2:
            continue
        # nommer temporairement
        samp.columns = [f"col{i}" for i in range(samp.shape[1])]

        # deviner colonnes
        ts_col = None
        d_col = None; t_col = None
        ax_col = None

        # timestamp par parsing
        for c in samp.columns:
            parsed = pd.to_datetime(samp[c].astype(str), errors="coerce")
            if parsed.notna().mean() >= 0.8 and parsed.notna().sum() >= 5:
                ts_col = c; break
        # si pas de ts, chercher date/time séparés
        if ts_col is None:
            for c in samp.columns:
                if samp[c].astype(str).head(50).apply(lambda x: bool(DATE_VAL_RE.search(x))).mean() >= 0.8:
                    d_col = c; break
            for c in samp.columns:
                if samp[c].astype(str).head(50).apply(lambda x: bool(TIME_VAL_RE.search(x))).mean() >= 0.8:
                    t_col = c; break

        # axis1 “counts-like”
        best_c, best_score = None, -1.0
        for c in samp.columns:
            s = pd.to_numeric(samp[c], errors="coerce")
            if s.notna().sum() == 0:
                continue
            nonneg = (s.dropna() >= 0).mean()
            frac_int = ((s.dropna() % 1 == 0).mean()) if s.dropna().size > 0 else 0
            score = 0.6*nonneg + 0.4*frac_int
            if score > best_score:
                best_score, best_c = score, c
        if best_score >= 0.8:
            ax_col = best_c

        if (ts_col is None and (d_col is None or t_col is None)) or ax_col is None:
            continue

        # lecture complète sans entête
        df = _try_read_no_header(path, delim, nrows=None)
        if df is None:
            continue
        df.columns = [f"col{i}" for i in range(df.shape[1])]

        # construire dt
        if ts_col is not None:
            dt = pd.to_datetime(df[ts_col].astype(str), errors="coerce")
        else:
            dt = pd.to_datetime(df[d_col].astype(str) + " " + df[t_col].astype(str), errors="coerce")
        keep = dt.notna()
        if keep.sum() == 0:
            continue

        axis1 = pd.to_numeric(df.loc[keep, ax_col], errors="coerce").astype("float32")
        out = pd.DataFrame({"dt": dt.loc[keep].astype("datetime64[ns]").values, "axis1": axis1.values})
        epoch_s = 60  # introuvable sans entête → fallback 60s
        if verbose_info:
            print(f"[INFO] {os.path.basename(path)} -> NO-HEADER, delim='{delim}', ts={ts_col}, d={d_col}, t={t_col}, axis={ax_col}, epoch={epoch_s}s")
        return out, epoch_s

    raise ValueError(f"Entête/format non reconnu dans {os.path.basename(path)} (datetime + axis1 introuvables).")