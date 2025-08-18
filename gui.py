#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UI Tkinter pour piloter le pipeline ZeroCount :
- Choix dossier CSV et dossier de sortie
- Mode 'counts' ou 'mg'
- Préréglages de cutpoints (Freedson / Evenson) + champs modifiables
- Algorithme non-wear (choi90 / strict60 / tolerant60) + paramètres (min, spikes, flancs)
- Fenêtre 07:00–23:00 (HH:MM)
- Parallélisme, Debug, Cache parquet
"""
from __future__ import annotations
import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import time
import numpy as np

from zero_count.pipeline import run_batch
from zero_count.intensity import Cutpoints, DEFAULT_COUNTS

APP_TITLE = "ZeroCount – Batch GUI"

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

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("820x700")
        self.resizable(True, True)

        self.var_input  = tk.StringVar(value="data_csv")
        self.var_output = tk.StringVar(value="out_accel")
        self.var_mode   = tk.StringVar(value="counts")
        self.var_preset = tk.StringVar(value="Freedson (Adult, 60s)")
        self.var_njobs  = tk.IntVar(value=max(1, os.cpu_count() - 1))

        # cutpoints (editables)
        self.var_sed   = tk.DoubleVar(value=DEFAULT_COUNTS.sedentary_max)
        self.var_light = tk.DoubleVar(value=DEFAULT_COUNTS.light_max)
        self.var_mod   = tk.DoubleVar(value=DEFAULT_COUNTS.moderate_max)
        self.var_vig   = tk.DoubleVar(value=DEFAULT_COUNTS.vigorous_min)

        # non-wear
        self.var_algo  = tk.StringVar(value="tolerant60")
        self.var_choi_min   = tk.IntVar(value=90)
        self.var_choi_spike = tk.IntVar(value=2)
        self.var_choi_flank = tk.IntVar(value=30)
        self.var_nw60_min   = tk.IntVar(value=60)
        self.var_nw60_spike = tk.IntVar(value=2)

        # window
        self.var_tstart = tk.StringVar(value="07:00")
        self.var_tend   = tk.StringVar(value="23:00")

        # flags
        self.var_debug  = tk.BooleanVar(value=True)
        self.var_debug_max = tk.IntVar(value=6)
        self.var_verbose = tk.BooleanVar(value=False)
        self.var_cache   = tk.BooleanVar(value=False)

        self._build()

    def _build(self):
        pad = {"padx": 8, "pady": 6}

        frm_paths = ttk.LabelFrame(self, text="Dossiers")
        frm_paths.pack(fill="x", **pad)

        ttk.Label(frm_paths, text="CSV (input)").grid(row=0, column=0, sticky="w")
        ttk.Entry(frm_paths, textvariable=self.var_input, width=70).grid(row=0, column=1, sticky="we", padx=6)
        ttk.Button(frm_paths, text="Parcourir…", command=self.browse_input).grid(row=0, column=2)

        ttk.Label(frm_paths, text="Sortie (output)").grid(row=1, column=0, sticky="w")
        ttk.Entry(frm_paths, textvariable=self.var_output, width=70).grid(row=1, column=1, sticky="we", padx=6)
        ttk.Button(frm_paths, text="Parcourir…", command=self.browse_output).grid(row=1, column=2)

        frm_opts = ttk.LabelFrame(self, text="Options d'analyse")
        frm_opts.pack(fill="x", **pad)

        ttk.Label(frm_opts, text="Mode").grid(row=0, column=0, sticky="w")
        ttk.OptionMenu(frm_opts, self.var_mode, self.var_mode.get(), "counts", "mg", command=self.on_mode_change).grid(row=0, column=1, sticky="w")

        ttk.Label(frm_opts, text="Cutpoints (préréglages)").grid(row=0, column=2, sticky="e")
        presets_menu = ttk.OptionMenu(frm_opts, self.var_preset, self.var_preset.get(), *PRESETS.keys(), command=self.apply_preset)
        presets_menu.grid(row=0, column=3, sticky="w")

        ttk.Label(frm_opts, text="Sedentary max").grid(row=1, column=0, sticky="w")
        ttk.Entry(frm_opts, textvariable=self.var_sed, width=10).grid(row=1, column=1, sticky="w")
        ttk.Label(frm_opts, text="Light max").grid(row=1, column=2, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.var_light, width=10).grid(row=1, column=3, sticky="w")
        ttk.Label(frm_opts, text="Moderate max").grid(row=1, column=4, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.var_mod, width=10).grid(row=1, column=5, sticky="w")
        ttk.Label(frm_opts, text="Vigorous min").grid(row=1, column=6, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.var_vig, width=10).grid(row=1, column=7, sticky="w")

        ttk.Label(frm_opts, text="Algorithme non-wear").grid(row=2, column=0, sticky="w")
        ttk.OptionMenu(frm_opts, self.var_algo, self.var_algo.get(), "tolerant60", "strict60", "choi90").grid(row=2, column=1, sticky="w")

        # non-wear params
        ttk.Label(frm_opts, text="choi_min (min)").grid(row=2, column=2, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.var_choi_min, width=6).grid(row=2, column=3, sticky="w")
        ttk.Label(frm_opts, text="choi_spike (min)").grid(row=2, column=4, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.var_choi_spike, width=6).grid(row=2, column=5, sticky="w")
        ttk.Label(frm_opts, text="choi_flank (min)").grid(row=2, column=6, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.var_choi_flank, width=6).grid(row=2, column=7, sticky="w")

        ttk.Label(frm_opts, text="nw60_min (min)").grid(row=3, column=2, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.var_nw60_min, width=6).grid(row=3, column=3, sticky="w")
        ttk.Label(frm_opts, text="nw60_spike (min)").grid(row=3, column=4, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.var_nw60_spike, width=6).grid(row=3, column=5, sticky="w")

        ttk.Label(frm_opts, text="Heure début (HH:MM)").grid(row=4, column=0, sticky="w")
        ttk.Entry(frm_opts, textvariable=self.var_tstart, width=8).grid(row=4, column=1, sticky="w")
        ttk.Label(frm_opts, text="Heure fin (HH:MM)").grid(row=4, column=2, sticky="e")
        ttk.Entry(frm_opts, textvariable=self.var_tend, width=8).grid(row=4, column=3, sticky="w")

        ttk.Label(frm_opts, text="N jobs").grid(row=4, column=4, sticky="e")
        ttk.Spinbox(frm_opts, from_=1, to=max(1, (os.cpu_count() or 8) * 2), textvariable=self.var_njobs, width=6).grid(row=4, column=5, sticky="w")

        ttk.Checkbutton(frm_opts, text="Debug plots", variable=self.var_debug).grid(row=5, column=0, sticky="w")
        ttk.Label(frm_opts, text="Max plots").grid(row=5, column=1, sticky="e")
        ttk.Spinbox(frm_opts, from_=0, to=50, textvariable=self.var_debug_max, width=6).grid(row=5, column=2, sticky="w")
        ttk.Checkbutton(frm_opts, text="Verbose header detect", variable=self.var_verbose).grid(row=5, column=3, sticky="w")
        ttk.Checkbutton(frm_opts, text="Use Parquet cache", variable=self.var_cache).grid(row=5, column=4, sticky="w")

        # Log + actions
        frm_run = ttk.LabelFrame(self, text="Exécution")
        frm_run.pack(fill="both", expand=True, **pad)
        self.txt = tk.Text(frm_run, height=18)
        self.txt.pack(fill="both", expand=True, padx=8, pady=8)

        btns = ttk.Frame(self)
        btns.pack(fill="x", **pad)
        ttk.Button(btns, text="Lancer", command=self.launch).pack(side="left")
        ttk.Button(btns, text="Quitter", command=self.destroy).pack(side="right")

    # Callbacks
    def browse_input(self):
        d = filedialog.askdirectory(title="Choisir le dossier des CSV", initialdir=self.var_input.get() or ".")
        if d:
            self.var_input.set(d)

    def browse_output(self):
        d = filedialog.askdirectory(title="Choisir le dossier de sortie", initialdir=self.var_output.get() or ".")
        if d:
            self.var_output.set(d)

    def on_mode_change(self, *_):
        # rien de spécial ici, les cutpoints restent éditables
        pass

    def apply_preset(self, *_):
        cp = PRESETS.get(self.var_preset.get())
        if cp:
            self.var_sed.set(cp.sedentary_max)
            self.var_light.set(cp.light_max)
            self.var_mod.set(cp.moderate_max)
            self.var_vig.set(cp.vigorous_min)

    def log(self, msg: str):
        self.txt.insert("end", msg + "\n")
        self.txt.see("end")
        self.update_idletasks()

    def launch(self):
        try:
            # validations
            inp = self.var_input.get().strip()
            out = self.var_output.get().strip()
            if not os.path.isdir(inp):
                messagebox.showerror("Erreur", f"Dossier CSV introuvable : {inp}")
                return
            os.makedirs(out, exist_ok=True)
            tstart = parse_time(self.var_tstart.get())
            tend   = parse_time(self.var_tend.get())
            if tstart >= tend:
                messagebox.showerror("Erreur", "Heure début doit être < heure fin.")
                return

            cutpoints = Cutpoints(
                sedentary_max=float(self.var_sed.get()),
                light_max=float(self.var_light.get()),
                moderate_max=float(self.var_mod.get()),
                vigorous_min=float(self.var_vig.get()),
            )
            nonwear_params = dict(
                choi_min=int(self.var_choi_min.get()),
                choi_spike=int(self.var_choi_spike.get()),
                choi_flank=int(self.var_choi_flank.get()),
                nw60_min=int(self.var_nw60_min.get()),
                nw60_spike=int(self.var_nw60_spike.get()),
            )

            # thread pour ne pas figer l'UI
            args = dict(
                input_dir=inp,
                output_dir=out,
                mode=self.var_mode.get(),
                nonwear_algo=self.var_algo.get(),
                n_jobs=int(self.var_njobs.get()),
                keep_start=tstart,
                keep_end=tend,
                debug_enabled=bool(self.var_debug.get()),
                debug_max_plots=int(self.var_debug_max.get()),
                verbose_info=bool(self.var_verbose.get()),
                nonwear_params=nonwear_params,
                cutpoints=cutpoints,
                use_parquet_cache=bool(self.var_cache.get()),
            )
            threading.Thread(target=self.run_pipeline, args=(args,), daemon=True).start()

        except Exception as e:
            messagebox.showerror("Erreur", str(e))

    def run_pipeline(self, args: dict):
        self.log("[INFO] Démarrage du pipeline…")
        for k, v in args.items():
            if k in ("nonwear_params", "cutpoints"):
                self.log(f"  {k} = {v}")
            else:
                self.log(f"  {k} = {v}")
        try:
            run_batch(**args)
            self.log("[OK] Terminé.")
            messagebox.showinfo("Terminé", "Pipeline terminé avec succès.")
        except SystemExit as e:
            self.log(str(e))
            messagebox.showwarning("Avertissement", str(e))
        except Exception as e:
            self.log(f"[ERREUR] {e}")
            messagebox.showerror("Erreur", str(e))

if __name__ == "__main__":
    App().mainloop()