#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import os
from datetime import time
from zero_count.pipeline import run_batch

# =========================
# CONFIG
# =========================
INPUT_DIR   = "data_csv"
OUTPUT_DIR  = "out_accel"

# Parallélisme
N_JOBS = max(1, os.cpu_count() - 1)

# Intensités
MODE = "counts"  # "counts" ou "mg"

# Non-wear
NONWEAR_ALGO = "tolerant60"  # "choi90" | "strict60" | "tolerant60" (NHANES)
NONWEAR_PARAMS = dict(  # minutes (converties selon l'epoch détecté)
    choi_min=90, choi_spike=2, choi_flank=30,
    nw60_min=60, nw60_spike=2
)

# Fenêtre journalière
KEEP_START = time(7, 0)
KEEP_END   = time(23, 0)


USE_PARQUET_CACHE = False  # <— ajoute ce flag



# DEBUG
DEBUG_ENABLED  = True
DEBUG_MAX_PLOTS = 6
VERBOSE_INFO    = True  # passe à True pour voir le header/délimiteur détectés par fichier

if __name__ == "__main__":
    run_batch(
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        mode=MODE,
        nonwear_algo=NONWEAR_ALGO,
        n_jobs=N_JOBS,
        keep_start=KEEP_START,
        keep_end=KEEP_END,
        debug_enabled=DEBUG_ENABLED,
        debug_max_plots=DEBUG_MAX_PLOTS,
        verbose_info=VERBOSE_INFO,
        nonwear_params=NONWEAR_PARAMS,
        use_parquet_cache=USE_PARQUET_CACHE,  # <— passe le flag
    )