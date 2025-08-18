#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Résumé par participant et par visite à partir de daily_summary.csv

Entrée attendue (colonnes minimales) :
- file, date, minutes_valid, sedentary_min, light_min, moderate_min, vigorous_min
- avg_counts_valid   <-- ajouté par le pipeline (moyenne des counts, non-wear exclu, par jour)

Sorties :
- visit1_summary.csv  (fichiers terminant par _1DataTable.csv)
- visit2_summary.csv  (fichiers terminant par _2DataTable.csv)

Règles :
- "journées valides" : jours avec minutes_valid >= 500
- Moyennes calculées sur les SEULS jours valides.
- Si un participant n'a AUCUN jour valide, il apparaît avec jours_valides = 0
  et les moyennes à NaN.

Usage :
    python build_visit_reports.py --input daily_summary.csv --outdir .
"""
from __future__ import annotations
import argparse
import os
import pandas as pd
import numpy as np
import sys

REQUIRED_COLS_BASE = [
    "file", "date", "minutes_valid",
    "sedentary_min", "light_min", "moderate_min", "vigorous_min"
]
OPTIONAL_COLS = ["avg_counts_valid"]  # nouvelle métrique par jour

def load_daily_summary(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    # Vérif colonnes requises
    missing = [c for c in REQUIRED_COLS_BASE if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans {os.path.basename(path)} : {missing}")

    # Gestion optionnelle de avg_counts_valid (si pipeline pas encore à jour)
    if "avg_counts_valid" not in df.columns:
        print("[WARN] Colonne 'avg_counts_valid' absente de daily_summary.csv — les moyennes correspondantes seront NaN.",
              file=sys.stderr)
        df["avg_counts_valid"] = np.nan

    # Types numériques
    num_cols = ["minutes_valid", "sedentary_min", "light_min", "moderate_min", "vigorous_min", "avg_counts_valid"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df[REQUIRED_COLS_BASE + OPTIONAL_COLS].copy()

def compute_visit_report(df: pd.DataFrame, visit_suffix: str) -> pd.DataFrame:
    """
    Agrège par participant (clé = 'file') pour une visite donnée.
    visit_suffix : '_1DataTable.csv' ou '_2DataTable.csv'
    """
    visit_df = df[df["file"].astype(str).str.endswith(visit_suffix)].copy()
    if visit_df.empty:
        return pd.DataFrame(columns=[
            "file", "jours_valides",
            "moy_minutes_valid", "moy_sedentary_min", "moy_light_min",
            "moy_moderate_min", "moy_vigorous_min", "moy_avg_counts_valid"
        ])

    # masque des jours valides
    valid_mask = (visit_df["minutes_valid"] >= 500)

    # tous les participants de la visite (même sans jour valide)
    all_participants = (visit_df[["file"]].drop_duplicates().set_index("file"))

    # 1) nb de jours valides par participant
    valid_counts = (visit_df[valid_mask]
                    .groupby("file")
                    .size()
                    .rename("jours_valides"))

    # 2) moyennes sur les jours valides
    mean_cols = ["minutes_valid", "sedentary_min", "light_min", "moderate_min", "vigorous_min", "avg_counts_valid"]
    means = (visit_df[valid_mask]
             .groupby("file")[mean_cols]
             .mean()
             .rename(columns={
                 "minutes_valid":   "moy_minutes_valid",
                 "sedentary_min":   "moy_sedentary_min",
                 "light_min":       "moy_light_min",
                 "moderate_min":    "moy_moderate_min",
                 "vigorous_min":    "moy_vigorous_min",
                 "avg_counts_valid":"moy_avg_counts_valid"
             }))

    # 3) fusion et finalisation
    out = all_participants.join(valid_counts, how="left").join(means, how="left")
    out["jours_valides"] = out["jours_valides"].fillna(0).astype(int)

    out = out.reset_index().sort_values(["file"])
    out = out[[
        "file", "jours_valides",
        "moy_minutes_valid", "moy_sedentary_min", "moy_light_min",
        "moy_moderate_min", "moy_vigorous_min", "moy_avg_counts_valid"
    ]]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", "-i", default="./out_accel/daily_summary.csv",
                    help="Chemin vers daily_summary.csv (par défaut: ./out_accel/daily_summary.csv)")
    ap.add_argument("--outdir", "-o", default=".",
                    help="Dossier de sortie pour les CSV générés (par défaut: .)")
    args = ap.parse_args()

    df = load_daily_summary(args.input)

    visit1 = compute_visit_report(df, visit_suffix="_1DataTable.csv")
    visit2 = compute_visit_report(df, visit_suffix="_2DataTable.csv")

    os.makedirs(args.outdir, exist_ok=True)
    path_v1 = os.path.join(args.outdir, "visit1_summary.csv")
    path_v2 = os.path.join(args.outdir, "visit2_summary.csv")

    visit1.to_csv(path_v1, index=False)
    visit2.to_csv(path_v2, index=False)

    print(f"OK: {path_v1}")
    print(f"OK: {path_v2}")

if __name__ == "__main__":
    main()