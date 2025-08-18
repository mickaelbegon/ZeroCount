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

import glob
import re
import queue
import sys
import time as ptime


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

        self.btn_launch = ttk.Button(btns, text="Lancer", command=self.launch)
        self.btn_launch.pack(side="left")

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
        def _append():
            self.txt.insert("end", msg + "\n")
            self.txt.see("end")
        self.after(0, _append)


    def _fmt_secs(self, s):
        if s is None or s != s:
            return "—"
        s = int(s)
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        if h > 0:
            return f"{h}h {m}m {sec}s"
        if m > 0:
            return f"{m}m {sec}s"
        return f"{sec}s"

    def _open_progress_window(self, total: int):
        # petite fenêtre dédiée
        self.prog_win = tk.Toplevel(self)
        self.prog_win.title("Progression")
        self.prog_win.geometry("360x180")
        self.prog_win.resizable(False, False)
        self.prog_win.transient(self)

        frm = ttk.Frame(self.prog_win, padding=8)
        frm.pack(fill="both", expand=True)

        self.pb = ttk.Progressbar(frm, orient="horizontal", mode="determinate", length=320)
        self.pb.pack(pady=6)

        self.lbl_counts_var  = tk.StringVar(value=f"0/{max(total,1)} fichiers")
        self.lbl_elapsed_var = tk.StringVar(value="Écoulé: 0s")
        self.lbl_eta_var     = tk.StringVar(value="Restant estimé: —")
        self.lbl_last_var    = tk.StringVar(value="")
        self.lbl_status_var  = tk.StringVar(value="En cours…")

        ttk.Label(frm, textvariable=self.lbl_counts_var).pack(anchor="w")
        ttk.Label(frm, textvariable=self.lbl_elapsed_var).pack(anchor="w")
        ttk.Label(frm, textvariable=self.lbl_eta_var).pack(anchor="w")
        ttk.Label(frm, text="Dernier fichier:").pack(anchor="w")
        ttk.Label(frm, textvariable=self.lbl_last_var, foreground="#555").pack(anchor="w")
        ttk.Label(frm, textvariable=self.lbl_status_var).pack(anchor="w")

        # init counters
        self.progress_done = 0
        self.progress_total = max(total, 1)
        self.ignored = 0
        self.last_file = ""

        self.pb["maximum"] = self.progress_total
        self.pb["value"] = 0

    def _refresh_progress_gui(self):
        if not hasattr(self, "prog_win") or not self.prog_win.winfo_exists():
            return
        done = self.progress_done + self.ignored
        total = max(self.progress_total, 1)
        elapsed = ptime.perf_counter() - getattr(self, "t0", ptime.perf_counter())
        eta = ( (total - done) * (elapsed / done) ) if done > 0 else float("nan")

        self.pb["maximum"] = total
        self.pb["value"] = min(done, total)
        self.lbl_counts_var.set(f"{done}/{total} fichiers")
        self.lbl_elapsed_var.set(f"Écoulé: {self._fmt_secs(elapsed)}")
        self.lbl_eta_var.set(f"Restant estimé: {self._fmt_secs(eta) if eta == eta else '—'}")
        if self.last_file:
            self.lbl_last_var.set(self.last_file)

    def _parse_and_update_progress(self, line: str):
        # Compte des fichiers ignorés + dernier nom de fichier vu
        if ".csv" in line:
            mfile = re.search(r"([A-Za-z0-9_\-]+\.csv)", line)
            if mfile:
                self.last_file = mfile.group(1)
        if "ignoré" in line:
            self.ignored += 1

        # Deux formats possibles pour joblib:
        # 1) "Done   X out of   Y | elapsed: ..."
        m = re.search(r"Done\s+(\d+)\s+out of\s+(\d+)", line)
        if m:
            self.progress_done = int(m.group(1))
            self.progress_total = int(m.group(2))
            self._refresh_progress_gui()
            return

        # 2) "Done  XXX tasks | elapsed: ..."
        m = re.search(r"Done\s+(\d+)\s+tasks", line)
        if m:
            self.progress_done = int(m.group(1))
            self._refresh_progress_gui()
            return

    def _poll_logs(self):
        # vide la file de logs/STDOUT et met à jour la progression
        try:
            while True:
                s = self._q.get_nowait()
                for line in s.splitlines():
                    self.log(line)
                    self._parse_and_update_progress(line)
        except queue.Empty:
            pass
        # replanifie tant que le worker tourne
        if getattr(self, "worker_thread", None) and self.worker_thread.is_alive():
            self.after(120, self._poll_logs)

    def _check_worker(self):
        if getattr(self, "worker_thread", None) and self.worker_thread.is_alive():
            self.after(300, self._check_worker)
        else:
            self._cleanup_after_run()

    def _cleanup_after_run(self):
        # restaure stdout/stderr
        if hasattr(self, "_stdout_old"):
            try:
                sys.stdout = self._stdout_old
                sys.stderr = self._stderr_old
            except Exception:
                pass
        self._refresh_progress_gui()
        if hasattr(self, "btn_launch"):
            self.btn_launch.config(state="normal")
        if hasattr(self, "lbl_status_var"):
            self.lbl_status_var.set("Terminé.")
        if hasattr(self, "prog_win") and self.prog_win.winfo_exists():
            # auto-fermeture légère
            self.prog_win.after(1500, self.prog_win.destroy)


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

            # Disable launch button
            if hasattr(self, "btn_launch"):
                self.btn_launch.config(state="disabled")

            # Nombre total de CSV à traiter (pour la progression)
            try:
                total = len(glob.glob(os.path.join(inp, "*.csv")))
            except Exception:
                total = 1
            self._open_progress_window(total)
            self.t0 = ptime.perf_counter()

            # file de logs + redirection stdout/stderr (capturer [Parallel])
            self._q = queue.Queue()
            self._stdout_old, self._stderr_old = sys.stdout, sys.stderr
            class _QueueWriter:
                def __init__(self, q): self.q = q
                def write(self, s):
                    if s: self.q.put(s)
                def flush(self): pass
            sys.stdout = sys.stderr = _QueueWriter(self._q)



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

            self.worker_thread = threading.Thread(target=self.run_pipeline, args=(args,), daemon=True)
            self.worker_thread.start()
            # Démarre le polling des logs et la surveillance du thread
            self._poll_logs()
            self._check_worker()

        except Exception as e:
            messagebox.showerror("Erreur", str(e))

    def run_pipeline(self, args: dict):

        try:
            self.log("[INFO] Démarrage du pipeline…")
            for k, v in args.items():
                self.log(f"  {k} = {v}")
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