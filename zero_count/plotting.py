from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from .intensity import intensity_thresholds, intensity_color, intensity_label

def plot_debug_day(day_df: pd.DataFrame,
                   intens_codes: np.ndarray,
                   nonwear_mask: np.ndarray,
                   mode: str,
                   file_label: str,
                   out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    t = pd.to_datetime(day_df["dt"])
    y = day_df["axis1"].astype(float).to_numpy()

    # sécurité: clamp des codes hors plage
    codes = intens_codes.astype(int).copy()
    codes[nonwear_mask] = 0
    codes[codes < 0] = 0
    codes[codes > 4] = 4


    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(t, y, linewidth=1.0, label="Axis1")

    # runs de codes
    c = codes
    idx = np.flatnonzero(np.r_[True, c[1:] != c[:-1], True])
    run_starts = idx[:-1]; run_ends = idx[1:]; run_vals = c[run_starts]
    used = set()
    for rs, re, val in zip(run_starts, run_ends, run_vals):
        start_t = t.iloc[rs]; end_t = t.iloc[re-1]
        color = intensity_color(int(val)); label = intensity_label(int(val))
        ax.axvspan(start_t, end_t, color=("gray" if val==0 else color), alpha=(0.20 if val==0 else 0.12),
                   label=(label if label not in used else None))
        used.add(label)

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
    ax.legend(loc="upper right", ncol=2, framealpha=0.9)

    day = str(pd.to_datetime(day_df["date"].iloc[0]).date())
    safe_label = os.path.splitext(os.path.basename(file_label))[0]
    out_path = os.path.join(out_dir, f"{safe_label}_{day}.png")
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close(fig)