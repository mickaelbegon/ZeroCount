from __future__ import annotations
import os, glob
import numpy as np
import pandas as pd
from datetime import time
from joblib import Parallel, delayed

from .io_utils import read_actigraph_datatable
from .nonwear import compute_nonwear
from .intensity import classify_intensity
from .plotting import plot_debug_day

def process_one_csv(path_csv: str,
                    mode: str,
                    nonwear_algo: str,
                    output_parquet_dir: str,
                    debug_dir: str,
                    keep_start: time,
                    keep_end: time,
                    debug_enabled: bool,
                    debug_budget: list[int],
                    verbose_info: bool,
                    nonwear_params: dict,
                    use_parquet_cache: bool) -> pd.DataFrame:
    base = os.path.splitext(os.path.basename(path_csv))[0]
    parquet_path = os.path.join(output_parquet_dir, base + ".parquet")

    if use_parquet_cache and os.path.exists(parquet_path):
        # Recharge les données minute/minute déjà calculées
        pm = pd.read_parquet(parquet_path)

        # Fenêtre 07:00–23:00
        tt = pd.to_datetime(pm["dt"]).dt.time
        keep = (tt >= keep_start) & (tt <= keep_end)
        pm = pm.loc[keep].copy()
        if pm.empty:
            return pd.DataFrame(columns=[
                "file", "date", "minutes_total_7_23", "minutes_nonwear", "minutes_valid",
                "sedentary_min", "light_min", "moderate_min", "vigorous_min"
            ])

        pm["date"] = pd.to_datetime(pm["dt"]).dt.date

        summaries = []
        for day, d in pm.groupby("date", sort=True):
            # On utilise directement les colonnes stockées
            total = len(d)
            nonwear_min = int(d["nonwear"].astype(bool).sum())
            valid = total - nonwear_min

            # intensity_code: 0=non-wear, 1..4 = intensités
            counts = np.bincount(d["intensity_code"].astype(np.int16), minlength=5)
            sedentary = int(counts[1])
            light = int(counts[2])
            moderate = int(counts[3])
            vigorous = int(counts[4])

            # après avoir filtré 07–23h dans le DataFrame per-minute 'pm'
            valid_mask = ~pm["nonwear"].astype(bool)
            avg_counts_valid = float(pm.loc[valid_mask, "axis1"].mean()) if valid_mask.any() else np.nan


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
                "avg_counts_valid": avg_counts_valid,
            })

            # (optionnel) DEBUG: replot sans recalcul
            # if debug_enabled and debug_budget[0] < debug_budget[1]:
            #     from .plotting import plot_debug_day
            #     plot_debug_day(d[["dt","axis1"]].assign(date=day),
            #                    d["intensity_code"].to_numpy(), d["nonwear"].to_numpy(),
            #                    mode, os.path.basename(path_csv), debug_dir)
            #     debug_budget[0] += 1

        return pd.DataFrame(summaries)


    try:
        df, epoch_s = read_actigraph_datatable(path_csv, verbose_info=verbose_info)
    except Exception as e:
        print(f"[WARN] {os.path.basename(path_csv)} ignoré : {e}")
        return pd.DataFrame(columns=[
            "file","date","minutes_total_7_23","minutes_nonwear","minutes_valid",
            "sedentary_min","light_min","moderate_min","vigorous_min"
        ])

    # Fenêtre 07:00 → 23:00
    tt = df["dt"].dt.time
    keep = (tt >= keep_start) & (tt <= keep_end)
    df = df.loc[keep, ["dt", "axis1"]].copy()
    if df.empty:
        return pd.DataFrame(columns=[
            "file","date","minutes_total_7_23","minutes_nonwear","minutes_valid",
            "sedentary_min","light_min","moderate_min","vigorous_min"
        ])

    df["date"] = df["dt"].dt.date
    summaries = []
    parquet_rows = []

    for day, d in df.groupby("date", sort=True):
        ax1 = d["axis1"].to_numpy(dtype=np.float32, copy=False)

        # Non-wear
        nw = compute_nonwear(ax1, mode, nonwear_algo, epoch_s, **nonwear_params)

        # Intensités
        intens = classify_intensity(ax1, mode)
        intens[nw] = 0

        counts = np.bincount(intens, minlength=5)
        total = len(d); nonwear_min=int(counts[0]); valid = total - nonwear_min
        sedentary=int(counts[1]); light=int(counts[2]); moderate=int(counts[3]); vigorous=int(counts[4])

        if valid > 0:
            avg_counts_valid = float(np.nanmean(ax1[~nw]))
        else:
            avg_counts_valid = np.nan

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
            "avg_counts_valid": avg_counts_valid,
        })

        parquet_rows.append(pd.DataFrame({
            "dt": d["dt"].to_numpy(),
            "date": np.array([day]*total, dtype="datetime64[D]"),
            "axis1": ax1,
            "nonwear": nw,
            "intensity_code": intens.astype(np.uint8),
        }))

        if debug_enabled and debug_budget[0] < debug_budget[1]:
            d_plot = d.copy(); d_plot["date"] = day
            plot_debug_day(d_plot, intens, nw, mode, os.path.basename(path_csv), debug_dir)
            debug_budget[0] += 1

    per_minute = pd.concat(parquet_rows, ignore_index=True)
    os.makedirs(output_parquet_dir, exist_ok=True)
    outpq = os.path.join(output_parquet_dir, os.path.splitext(os.path.basename(path_csv))[0] + ".parquet")
    per_minute.to_parquet(outpq, index=False)

    return pd.DataFrame(summaries)

def run_batch(input_dir: str,
              output_dir: str,
              mode: str,
              nonwear_algo: str,
              n_jobs: int,
              keep_start: time,
              keep_end: time,
              debug_enabled: bool,
              debug_max_plots: int,
              verbose_info: bool,
              nonwear_params: dict,
              use_parquet_cache: bool):
    parquet_dir = os.path.join(output_dir, "parquet_data")
    debug_dir   = os.path.join(output_dir, "debug_plots")
    os.makedirs(output_dir, exist_ok=True)
    if debug_enabled:
        os.makedirs(debug_dir, exist_ok=True)

    csvs = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
    if not csvs:
        raise SystemExit(f"Aucun CSV trouvé dans {input_dir}")

    debug_budget = [0, debug_max_plots]  # [compteur, max]
    results = Parallel(n_jobs=n_jobs, prefer="processes", verbose=10)(
        delayed(process_one_csv)(
            p, mode, nonwear_algo, parquet_dir, debug_dir, keep_start, keep_end,
            debug_enabled, debug_budget, verbose_info, nonwear_params,
            use_parquet_cache
        )
        for p in csvs
    )

    daily = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
    if daily.empty:
        print("Aucun résumé produit (tous fichiers ignorés ?).")
        return

    daily = daily.sort_values(["file","date"]).reset_index(drop=True)
    daily_out_csv = os.path.join(output_dir, "daily_summary.csv")
    daily_out_pq  = os.path.join(output_dir, "daily_summary.parquet")
    daily.to_csv(daily_out_csv, index=False); daily.to_parquet(daily_out_pq, index=False)

    # Agrégat global (tous fichiers confondus)
    # Agrégat global (tous fichiers confondus) — sommes + moyenne pondérée des counts valides
    sums = (daily.groupby("date", as_index=False)
                 .agg({"minutes_total_7_23":"sum",
                       "minutes_nonwear":"sum",
                       "minutes_valid":"sum",
                       "sedentary_min":"sum",
                       "light_min":"sum",
                       "moderate_min":"sum",
                       "vigorous_min":"sum"}))

    # num = Σ(avg_counts_valid_jour * minutes_valid_jour) ; w = Σ minutes_valid_jour
    num = (daily.assign(_wprod=daily["avg_counts_valid"] * daily["minutes_valid"])
                 .groupby("date")["_wprod"]
                 .sum(min_count=1))
    w   = (daily.groupby("date")["minutes_valid"]
                 .sum(min_count=1))

    # Division 100% sûre via NumPy (NaN si w<=0 ou w NaN)
    dfw = pd.DataFrame({"num": num.astype(float), "w": w.astype(float)})
    w_arr   = dfw["w"].to_numpy(dtype="float64")
    num_arr = dfw["num"].to_numpy(dtype="float64")
    avg_arr = np.divide(
        num_arr, w_arr,
        out=np.full_like(w_arr, np.nan, dtype="float64"),
        where=(w_arr > 0)
    )
    avg_series = pd.Series(avg_arr, index=dfw.index, name="avg_counts_valid")

    agg = sums.merge(avg_series.reset_index(), on="date", how="left")

    agg_out_csv = os.path.join(output_dir, "daily_summary_all_files.csv")
    agg_out_pq  = os.path.join(output_dir, "daily_summary_all_files.parquet")
    agg.to_csv(agg_out_csv, index=False); agg.to_parquet(agg_out_pq, index=False)

    print(f"OK. Résumés dans {output_dir} ; données minute/minute (Parquet) dans {parquet_dir}")
    if debug_enabled:
        print(f"Figures DEBUG (max {debug_max_plots}) dans {debug_dir}")