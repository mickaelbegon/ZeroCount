#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GUI simple (1 fichier) avec:
- 2 figures côte à côte (analyse précédente à gauche, analyse courante à droite)
- 1 tableau récapitulatif qui cumule une ligne par analyse
- Navigation par jour (combobox + boutons ◀ ▶)

Dépendances internes:
    zero_count.io_utils.read_actigraph_datatable
    zero_count.nonwear.compute_nonwear
    zero_count.intensity (classify_intensity, intensity_thresholds, intensity_color, Cutpoints)

Lancer:
    python gui_single.py
"""
from __future__ import annotations

import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from zero_count.io_utils import read_actigraph_datatable
from zero_count.nonwear import compute_nonwear
from zero_count.intensity import (
    classify_intensity,
    intensity_thresholds,
    intensity_color,
    Cutpoints,
    DEFAULT_COUNTS,
)

APP_TITLE = "ZeroCount – Single File Analyzer"

# Préréglages de cutpoints
PRESETS = {
    "Freedson (Adult, 60s)": Cutpoints(99, 2019, 5998, 5999),
    "Evenson (Youth, 60s)":  Cutpoints(99, 2295, 4011, 4012),
}

def parse_time(hhmm: str) -> time:
    try:
        hh, mm = hhmm.strip().split(":")
        hh = int(hh); mm = int(mm)
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            raise ValueError
        return time(hh, mm)
    except Exception:
        raise ValueError(f"Heure invalide: '{hhmm}' (attendu HH:MM)")

def rle_bool(a: np.ndarray):
    """Run-Length Encoding pour bool ou petites classes."""
    if a.size == 0:
        return np.array([], int), np.array([], int), np.array([], a.dtype)
    diff = np.diff(a, prepend=a[0])
    idx = np.flatnonzero(diff != 0)
    starts = np.r_[0, idx + 0]  # début des runs
    lengths = np.diff(np.r_[starts, a.size])
    values = a[starts]
    return starts, lengths, values

class SingleAnalyzer(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1200x800")
        self.minsize(1000, 700)

        # état courant
        self.current_path = tk.StringVar(value="")
        self.mode_var = tk.StringVar(value="counts")
        self.preset_var = tk.StringVar(value="Freedson (Adult, 60s)")
        self.sed_var = tk.DoubleVar(value=DEFAULT_COUNTS.sedentary_max)
        self.light_var = tk.DoubleVar(value=DEFAULT_COUNTS.light_max)
        self.mod_var = tk.DoubleVar(value=DEFAULT_COUNTS.moderate_max)
        self.vig_var = tk.DoubleVar(value=DEFAULT_COUNTS.vigorous_min)

        self.algo_var = tk.StringVar(value="tolerant60")
        self.choi_min_var = tk.IntVar(value=90)
        self.choi_spike_var = tk.IntVar(value=2)
        self.choi_flank_var = tk.IntVar(value=30)
        self.nw60_min_var = tk.IntVar(value=60)
        self.nw60_spike_var = tk.IntVar(value=2)

        self.tstart_var = tk.StringVar(value="07:00")
        self.tend_var = tk.StringVar(value="23:00")
        self.valid_min_cut_var = tk.IntVar(value=500)

        # espace résultats
        self.prev_result = None  # dict structure (voir _result_struct)
        self.curr_result = None

        # UI
        self._build_ui()

    # ---------- UI
    def _build_ui(self):
        pad = {"padx": 8, "pady": 6}

        # Fichier + actions
        frm_top = ttk.LabelFrame(self, text="Fichier & Actions")
        frm_top.pack(fill="x", **pad)

        ttk.Label(frm_top, text="Fichier CSV:").grid(row=0, column=0, sticky="w")
        ttk.Entry(frm_top, textvariable=self.current_path, width=80).grid(row=0, column=1, sticky="we", padx=6)
        ttk.Button(frm_top, text="Charger…", command=self.select_file).grid(row=0, column=2)
        ttk.Button(frm_top, text="Analyser", command=self.run_analysis).grid(row=0, column=3, padx=8)

        frm_opts = ttk.LabelFrame(self, text="Options")
        frm_opts.pack(fill="x", **pad)

        # Ligne 1 : Mode + Preset + Cutpoints
        ttk.Label(frm_opts, text="Mode").grid(row=0, column=0, sticky="w")
        ttk.OptionMenu(frm_opts, self.mode_var, self.mode_var.get(), "counts", "mg", command=self._on_mode).grid(row=0, column=1, sticky="w")

        ttk.Label(frm_opts, text="Préréglages cutpoints").grid(row=0, column=2, sticky="e")
        ttk.OptionMenu(frm_opts, self.preset_var, self.preset_var.get(), *PRESETS.keys(), command=self._apply_preset).grid(row=0, column=3, sticky="w")

        ttk.Label(frm_opts, text="Sedentary max").grid(row=0, column=4, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.sed_var, width=10).grid(row=0, column=5, sticky="w")
        ttk.Label(frm_opts, text="Light max").grid(row=0, column=6, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.light_var, width=10).grid(row=0, column=7, sticky="w")
        ttk.Label(frm_opts, text="Moderate max").grid(row=0, column=8, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.mod_var, width=10).grid(row=0, column=9, sticky="w")
        ttk.Label(frm_opts, text="Vigorous min").grid(row=0, column=10, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.vig_var, width=10).grid(row=0, column=11, sticky="w")

        # Ligne 2 : Non-wear + params
        ttk.Label(frm_opts, text="Algo non-wear").grid(row=1, column=0, sticky="w")
        ttk.OptionMenu(frm_opts, self.algo_var, self.algo_var.get(), "tolerant60", "strict60", "choi90").grid(row=1, column=1, sticky="w")

        ttk.Label(frm_opts, text="choi_min").grid(row=1, column=2, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.choi_min_var, width=6).grid(row=1, column=3, sticky="w")
        ttk.Label(frm_opts, text="choi_spike").grid(row=1, column=4, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.choi_spike_var, width=6).grid(row=1, column=5, sticky="w")
        ttk.Label(frm_opts, text="choi_flank").grid(row=1, column=6, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.choi_flank_var, width=6).grid(row=1, column=7, sticky="w")

        ttk.Label(frm_opts, text="nw60_min").grid(row=1, column=8, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.nw60_min_var, width=6).grid(row=1, column=9, sticky="w")
        ttk.Label(frm_opts, text="nw60_spike").grid(row=1, column=10, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.nw60_spike_var, width=6).grid(row=1, column=11, sticky="w")

        # Ligne 3 : Fenêtre horaire + validité
        ttk.Label(frm_opts, text="Début (HH:MM)").grid(row=2, column=0, sticky="w")
        ttk.Entry(frm_opts, textvariable=self.tstart_var, width=8).grid(row=2, column=1, sticky="w")
        ttk.Label(frm_opts, text="Fin (HH:MM)").grid(row=2, column=2, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.tend_var, width=8).grid(row=2, column=3, sticky="w")

        ttk.Label(frm_opts, text="Seuil journée valide (min)").grid(row=2, column=4, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.valid_min_cut_var, width=8).grid(row=2, column=5, sticky="w")

        for i in range(12):
            frm_opts.grid_columnconfigure(i, weight=1)

        # Navigation jour
        frm_nav = ttk.LabelFrame(self, text="Navigation par jour")
        frm_nav.pack(fill="x", **pad)
        ttk.Button(frm_nav, text="◀", width=3, command=self.prev_day).pack(side="left")
        ttk.Button(frm_nav, text="▶", width=3, command=self.next_day).pack(side="left", padx=(4, 12))
        ttk.Label(frm_nav, text="Jour:").pack(side="left")
        self.day_var = tk.StringVar(value="")
        self.day_cb = ttk.Combobox(frm_nav, textvariable=self.day_var, state="readonly", width=18, values=[])
        self.day_cb.pack(side="left")
        self.day_cb.bind("<<ComboboxSelected>>", lambda e: self.update_figures())

        # Figures côte à côte
        frm_figs = ttk.Frame(self)
        frm_figs.pack(fill="both", expand=True, **pad)

        self.fig_left = Figure(figsize=(5.6, 3.8), dpi=100)
        self.ax_left = self.fig_left.add_subplot(111)
        self.canvas_left = FigureCanvasTkAgg(self.fig_left, master=frm_figs)
        self.canvas_left.get_tk_widget().pack(side="left", fill="both", expand=True, padx=(0,6))

        self.fig_right = Figure(figsize=(5.6, 3.8), dpi=100)
        self.ax_right = self.fig_right.add_subplot(111)
        self.canvas_right = FigureCanvasTkAgg(self.fig_right, master=frm_figs)
        self.canvas_right.get_tk_widget().pack(side="left", fill="both", expand=True, padx=(6,0))

        # Tableau des analyses
        frm_tbl = ttk.LabelFrame(self, text="Résumés d'analyses (une ligne par exécution)")
        frm_tbl.pack(fill="both", expand=False, **pad)

        cols = ("file","mode","algo","cutpoints","start_end","valid_days",
                "moy_min_valid","moy_sed","moy_light","moy_mod","moy_vig","moy_avg_counts")
        self.tree = ttk.Treeview(frm_tbl, columns=cols, show="headings", height=8)
        headers = {
            "file":"Fichier",
            "mode":"Mode",
            "algo":"Non-wear",
            "cutpoints":"Cutpoints",
            "start_end":"Fenêtre",
            "valid_days":"Jours valides",
            "moy_min_valid":"Moy Minutes valides",
            "moy_sed":"Moy Sédentaire",
            "moy_light":"Moy Légère",
            "moy_mod":"Moy Modérée",
            "moy_vig":"Moy Intense",
            "moy_avg_counts":"Moy Counts (valid)",
        }
        for c in cols:
            self.tree.heading(c, text=headers[c])
            self.tree.column(c, width=120, stretch=True)
        self.tree.pack(fill="both", expand=True)

    # ---------- Actions
    def select_file(self):
        p = filedialog.askopenfilename(
            title="Choisir un fichier ActiGraph DataTable",
            filetypes=[("CSV","*.csv"), ("Tous","*.*")]
        )
        if p:
            self.current_path.set(p)

    def _on_mode(self, *_):
        # rien de spécial: cutpoints restent éditables
        pass

    def _apply_preset(self, *_):
        cp = PRESETS.get(self.preset_var.get())
        if not cp: return
        self.sed_var.set(cp.sedentary_max)
        self.light_var.set(cp.light_max)
        self.mod_var.set(cp.moderate_max)
        self.vig_var.set(cp.vigorous_min)

    def run_analysis(self):
        path = self.current_path.get().strip()
        if not path or not os.path.isfile(path):
            messagebox.showerror("Erreur", "Veuillez choisir un fichier CSV valide.")
            return
        try:
            tstart = parse_time(self.tstart_var.get())
            tend   = parse_time(self.tend_var.get())
            if tstart >= tend:
                messagebox.showerror("Erreur", "Heure début doit être < heure fin.")
                return
        except Exception as e:
            messagebox.showerror("Erreur", str(e))
            return

        # Prépare critères
        mode = self.mode_var.get()
        cutpoints = Cutpoints(
            sedentary_max=float(self.sed_var.get()),
            light_max=float(self.light_var.get()),
            moderate_max=float(self.mod_var.get()),
            vigorous_min=float(self.vig_var.get()),
        )
        algo = self.algo_var.get()
        nw_params = dict(
            choi_min=int(self.choi_min_var.get()),
            choi_spike=int(self.choi_spike_var.get()),
            choi_flank=int(self.choi_flank_var.get()),
            nw60_min=int(self.nw60_min_var.get()),
            nw60_spike=int(self.nw60_spike_var.get()),
        )
        valid_cut = int(self.valid_min_cut_var.get())

        try:
            # Lecture
            df, epoch_s = read_actigraph_datatable(path, verbose_info=False)
            # Filtrage horaire
            tt = df["dt"].dt.time
            keep = (tt >= tstart) & (tt <= tend)
            df = df.loc[keep, ["dt", "axis1"]].copy()
            if df.empty:
                raise ValueError("Aucune donnée dans la fenêtre horaire choisie.")
            df["date"] = df["dt"].dt.date

            # Par jour: non-wear, intensités, résumé + structures de tracé
            day_map = {}   # date -> dict(dt, axis1, nonwear, intens, thresholds)
            rows = []      # lignes par jour
            for day, d in df.groupby("date", sort=True):
                ax1 = d["axis1"].to_numpy(dtype=np.float32, copy=False)
                nw = compute_nonwear(ax1, mode, algo, epoch_s, **nw_params)
                intens = classify_intensity(ax1, mode, cutpoints=cutpoints)
                intens[nw] = 0

                # Comptages
                counts = np.bincount(intens, minlength=5)
                total = len(d)
                nonwear_min = int(counts[0])
                valid = total - nonwear_min
                sedentary = int(counts[1]); light = int(counts[2]); moderate = int(counts[3]); vigorous = int(counts[4])
                avg_counts_valid = float(np.nanmean(ax1[~nw])) if valid > 0 else np.nan

                rows.append({
                    "file": os.path.basename(path),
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

                day_map[day] = dict(
                    dt=d["dt"].to_numpy(),
                    axis1=ax1,
                    nonwear=nw,
                    intens=intens.astype(np.uint8),
                    thresholds=intensity_thresholds(mode, cutpoints),
                )

            daily = pd.DataFrame(rows).sort_values("date")
            # Statistiques sur jours valides
            valid_mask = daily["minutes_valid"] >= valid_cut
            nb_valid = int(valid_mask.sum())
            means = daily.loc[valid_mask, ["minutes_valid","sedentary_min","light_min","moderate_min","vigorous_min","avg_counts_valid"]].mean()

            # prépare résultat courant
            result = dict(
                file=os.path.basename(path),
                mode=mode,
                algo=algo,
                cutpoints_label=self.preset_var.get(),
                start_end=f"{self.tstart_var.get()}–{self.tend_var.get()}",
                valid_days=nb_valid,
                means=means,        # Series
                daily=daily,        # DataFrame
                day_map=day_map,    # dict pour graph
            )

            # pousser ligne dans tableau
            self.tree.insert("", "end", values=(
                result["file"],
                result["mode"],
                result["algo"],
                result["cutpoints_label"],
                result["start_end"],
                result["valid_days"],
                f"{means['minutes_valid']:.1f}" if nb_valid>0 else "NaN",
                f"{means['sedentary_min']:.1f}" if nb_valid>0 else "NaN",
                f"{means['light_min']:.1f}" if nb_valid>0 else "NaN",
                f"{means['moderate_min']:.1f}" if nb_valid>0 else "NaN",
                f"{means['vigorous_min']:.1f}" if nb_valid>0 else "NaN",
                f"{means['avg_counts_valid']:.1f}" if nb_valid>0 else "NaN",
            ))

            # décaler analyse précédente -> gauche
            self.prev_result = self.curr_result
            self.curr_result = result

            # alimenter combobox des jours depuis l’analyse courante
            days = [str(d) for d in self.curr_result["daily"]["date"].tolist()]
            self.day_cb["values"] = days
            if days:
                self.day_var.set(days[0])
            self.update_figures()

        except Exception as e:
            messagebox.showerror("Erreur d'analyse", str(e))

    # ---------- Navigation jours
    def _current_day_index(self) -> int:
        vals = list(self.day_cb["values"])
        if not vals: return -1
        try:
            return vals.index(self.day_var.get())
        except ValueError:
            return 0

    def prev_day(self):
        vals = list(self.day_cb["values"])
        if not vals: return
        i = (self._current_day_index() - 1) % len(vals)
        self.day_var.set(vals[i])
        self.update_figures()

    def next_day(self):
        vals = list(self.day_cb["values"])
        if not vals: return
        i = (self._current_day_index() + 1) % len(vals)
        self.day_var.set(vals[i])
        self.update_figures()

    # ---------- Tracé
    def update_figures(self):
        # Efface
        for ax in (self.ax_left, self.ax_right):
            ax.clear()

        sel_day_str = self.day_var.get()
        if not sel_day_str:
            self._render_empty(self.ax_left, "Aucune analyse précédente")
            self._render_empty(self.ax_right, "Choisir un jour")
            self.canvas_left.draw(); self.canvas_right.draw()
            return

        sel_day = pd.to_datetime(sel_day_str).date()

        # Droite = analyse courante
        if self.curr_result and sel_day in self.curr_result["day_map"]:
            self._render_day(self.ax_right, self.curr_result["day_map"][sel_day],
                             title=f"Courant • {self.curr_result['file']} • {sel_day}")
        else:
            self._render_empty(self.ax_right, "Jour inexistant (courant)")

        # Gauche = précédente (même jour si dispo)
        if self.prev_result and sel_day in self.prev_result["day_map"]:
            self._render_day(self.ax_left, self.prev_result["day_map"][sel_day],
                             title=f"Précédent • {self.prev_result['file']} • {sel_day}")
        else:
            msg = "Aucune analyse précédente" if not self.prev_result else "Jour inexistant (précédent)"
            self._render_empty(self.ax_left, msg)

        self.canvas_left.draw()
        self.canvas_right.draw()

    def _render_empty(self, ax, msg: str):
        ax.axis("off")
        ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=12, color="#666", transform=ax.transAxes)

    def _render_day(self, ax, daydic: dict, title: str):
        dt = daydic["dt"]
        x = pd.to_datetime(dt)  # datetimes
        y = daydic["axis1"]
        intens = daydic["intens"]
        nw = daydic["nonwear"]
        thr = daydic["thresholds"]  # [sed, light, mod, vig]

        # fond coloré par intensité (runs)
        starts, lengths, values = rle_bool(intens)
        for s, L, v in zip(starts, lengths, values):
            color = intensity_color(int(v))
            # non-wear déjà code 0 (gris dans intensity_color) → alpha un peu plus fort
            alpha = 0.22 if v > 0 else 0.32
            ax.axvspan(x[s], x[s+L-1], color=color, alpha=alpha, linewidth=0)

        # signal
        ax.plot(x, y, lw=1.0, label="Axis1")

        # lignes de seuils (mode counts)
        if self.mode_var.get() == "counts":
            sed, lig, mod, vig = thr
            ax.axhline(sed, ls="--", lw=0.8, color="#555", label="Sed max")
            ax.axhline(lig, ls="--", lw=0.8, color="#6a1b9a", label="Light max")
            ax.axhline(mod, ls="--", lw=0.8, color="#0277bd", label="Moderate max")
            ax.axhline(vig, ls="--", lw=0.8, color="#c62828", label="Vigorous min")

        ax.set_title(title)
        ax.set_xlabel("Heure")
        ax.set_ylabel("Counts/min" if self.mode_var.get()=="counts" else "mg")
        ax.legend(loc="upper right", fontsize=8, ncol=2, frameon=False)
        ax.grid(True, alpha=0.25)

def main():
    app = SingleAnalyzer()
    app.mainloop()

if __name__ == "__main__":
    main()