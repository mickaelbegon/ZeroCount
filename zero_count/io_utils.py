from __future__ import annotations
import csv, re
import os
import pandas as pd
import numpy as np
from typing import Tuple, Optional, List
import warnings

ENCODINGS = ["utf-8", "utf-8-sig", "latin-1", "cp1252", "utf-16", "utf-16le", "utf-16be"]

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
    """
    Retourne une colonne 'timestamp' si:
      - nom proche d'un alias timestamp (pas un alias 'date' seule)
      - ET les valeurs contiennent des heures (au moins un ':').
    """
    for c in df.columns:
        lc = _normalize_name(c)
        if lc in TS_ALIASES and lc not in DATE_ALIASES:
            s = df[c].astype(str).head(50)
            if s.str.contains(":").any():
                return c
    # Heuristique par parsing (on évite le warning en le masquant ici)
    for c in df.columns:
        lc = _normalize_name(c)
        if lc in DATE_ALIASES:
            continue
        s = df[c].astype(str).head(50)
        if not s.str.contains(r":").any():
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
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
    # Priorité à Date+Time s'ils existent (évite d'écraser l'heure si 'Date' est pris pour un timestamp)
    if date_col is not None and time_col is not None:
        cat = (df[date_col].astype(str) + " " + df[time_col].astype(str))
        for fmt in ("%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S"):
            try:
                return pd.to_datetime(cat, format=fmt)
            except Exception:
                pass
        return pd.to_datetime(cat, errors="coerce")

    if ts_col is not None:
        s = df[ts_col].astype(str)
        for fmt in ("%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S"):
            try:
                return pd.to_datetime(s, format=fmt)
            except Exception:
                pass
        return pd.to_datetime(s, errors="coerce")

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
    # Essaie plusieurs encodages et deux moteurs
    for enc in ENCODINGS:
        try:
            return pd.read_csv(
                path, skiprows=skiprows, header=0, delimiter=delimiter,
                nrows=nrows, quoting=csv.QUOTE_MINIMAL, engine="python",
                on_bad_lines="skip", encoding=enc
            )
        except Exception:
            try:
                return pd.read_csv(
                    path, skiprows=skiprows, header=0, delimiter=delimiter,
                    nrows=nrows, quoting=csv.QUOTE_MINIMAL, on_bad_lines="skip",
                    encoding=enc
                )
            except Exception:
                continue
    return None

def _try_read_no_header(path: str, delimiter: str, nrows: Optional[int] = None) -> Optional[pd.DataFrame]:
    for enc in ENCODINGS:
        try:
            return pd.read_csv(
                path, header=None, delimiter=delimiter, nrows=nrows,
                engine="python", quoting=csv.QUOTE_MINIMAL, on_bad_lines="skip",
                encoding=enc
            )
        except Exception:
            try:
                return pd.read_csv(
                    path, header=None, delimiter=delimiter, nrows=nrows,
                    quoting=csv.QUOTE_MINIMAL, on_bad_lines="skip", encoding=enc
                )
            except Exception:
                continue
    return None


def read_actigraph_datatable(path: str, max_scan_lines: int = 200, verbose_info: bool = False) -> tuple[pd.DataFrame, int]:
    """
    Essaie chaque ligne 0..max_scan_lines comme entête avec délimiteurs sniffés.
    Fast-path ActiGraph pour "Date, Time, Axis1".
    Fallback sans entête si nécessaire.
    Retourne (df[['dt','axis1']], epoch_seconds).
    """
    # pré-lecture pour epoch et entête
    lines_head = []
    chosen_encoding = None
    for enc in ENCODINGS:
        try:
            with open(path, 'r', encoding=enc, errors='strict') as f:
                lines_head = []
                for i, line in enumerate(f):
                    if i > max_scan_lines: break
                    lines_head.append(line.rstrip("\n"))
            chosen_encoding = enc
            break
        except Exception:
            continue
    if chosen_encoding is None:
        # dernier recours: lecture permissive
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            for i, line in enumerate(f):
                if i > max_scan_lines: break
                lines_head.append(line.rstrip("\n"))
        chosen_encoding = 'utf-8'

    delims = _sniff_delimiters(path)

    # ---- FAST-PATH: ligne "Date, Time, Axis1" explicite ----
    fast_header_idx = None
    fast_delim = None
    for i, line in enumerate(lines_head):
        m = re.match(r'^\s*"?Date"?\s*([,;\t])\s*"?Time"?\s*\1.*?(Axis\s*1|Axis_?1|Axis1)\b', line, flags=re.IGNORECASE)
        if m:
            fast_header_idx = i
            fast_delim = m.group(1)
            break
    if fast_header_idx is not None:
        for delim in [fast_delim] + [d for d in delims if d != fast_delim]:
            df = _try_read_csv(path, fast_header_idx, delim, nrows=None)
            if df is not None and df.shape[1] >= 2:
                df.columns = [c.strip() for c in df.columns]
                # préférer Date+Time si présents
                ts_col = _guess_timestamp_col(df)
                d_col, t_col = _guess_date_time_cols(df)
                if d_col is not None and t_col is not None:
                    ts_col = None  # ne pas traiter 'Date' comme un timestamp unique
                dt = _build_dt(df, d_col, t_col, ts_col)
                keep = dt.notna()
                if keep.sum() > 0:
                    ax_col = _find_axis1_col(df)
                    if ax_col is None:
                        # alias simple 'Axis1' est attendu dans ce fast-path, sinon on continue
                        continue
                    axis1 = pd.to_numeric(df.loc[keep, ax_col], errors="coerce").astype("float32")
                    out = pd.DataFrame({"dt": dt.loc[keep].astype("datetime64[ns]").values, "axis1": axis1.values})
                    epoch_s = detect_epoch_seconds(path, fast_header_idx)
                    if verbose_info:
                        print(f"[INFO] {os.path.basename(path)} -> header@{fast_header_idx}, delim='{delim}', fast-path ActiGraph, epoch={epoch_s}s")
                    return out, epoch_s
        # sinon, on retombera sur le chemin général ci-dessous

    # ---- Chemin général: header candidates x delimiters ----
    for header_idx in range(min(len(lines_head), max_scan_lines+1)):
        for delim in delims:
            samp = _try_read_csv(path, header_idx, delim, nrows=5)
            if samp is None or samp.shape[1] < 2:
                continue
            samp.columns = [c.strip() for c in samp.columns]

            ts_col = _guess_timestamp_col(samp)
            d_col, t_col = _guess_date_time_cols(samp)
            # si on a Date+Time, on force l'usage de D+T (ne pas prendre 'Date' pour ts_col)
            if d_col is not None and t_col is not None:
                ts_col = None
            elif ts_col is None:
                continue  # aucun schéma temporel exploitable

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

    # ---- Fallback SANS ENTÊTE ----
    for delim in delims:
        samp = _try_read_no_header(path, delim, nrows=50)
        if samp is None or samp.shape[1] < 2:
            continue
        samp.columns = [f"col{i}" for i in range(samp.shape[1])]

        ts_col = None; d_col = None; t_col = None
        # timestamp si présence d'heure
        for c in samp.columns:
            vals = samp[c].astype(str).head(50)
            if not vals.str.contains(r":").any():
                continue
            parsed = pd.to_datetime(vals, errors="coerce")
            if parsed.notna().mean() >= 0.8 and parsed.notna().sum() >= 5:
                ts_col = c; break
        if ts_col is None:
            for c in samp.columns:
                if samp[c].astype(str).head(50).str.contains(DATE_VAL_RE).any():
                    d_col = c; break
            for c in samp.columns:
                if samp[c].astype(str).head(50).str.contains(TIME_VAL_RE).any():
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
        ax_col = best_c if best_score >= 0.8 else None

        if (ts_col is None and (d_col is None or t_col is None)) or ax_col is None:
            continue

        df = _try_read_no_header(path, delim, nrows=None)
        if df is None:
            continue
        df.columns = [f"col{i}" for i in range(df.shape[1])]

        if ts_col is not None:
            dt = pd.to_datetime(df[ts_col].astype(str), errors="coerce")
        else:
            dt = pd.to_datetime(df[d_col].astype(str) + " " + df[t_col].astype(str), errors="coerce")
        keep = dt.notna()
        if keep.sum() == 0:
            continue

        axis1 = pd.to_numeric(df.loc[keep, ax_col], errors="coerce").astype("float32")
        out = pd.DataFrame({"dt": dt.loc[keep].astype("datetime64[ns]").values, "axis1": axis1.values})
        epoch_s = 60
        if verbose_info:
            print(f"[INFO] {os.path.basename(path)} -> NO-HEADER, delim='{delim}', ts={ts_col}, d={d_col}, t={t_col}, axis={ax_col}, epoch={epoch_s}s")
        return out, epoch_s

    raise ValueError(f"Entête/format non reconnu dans {os.path.basename(path)} (datetime + axis1 introuvables).")