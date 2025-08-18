#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, os
from datetime import time
from zero_count.pipeline import run_batch
from zero_count.intensity import Cutpoints

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gui", action="store_true", help="Lance l'interface graphique")
    ap.add_argument("--input", default="data_csv")
    ap.addargument = ap.add_argument  # alias rapide
    ap.addargument("--output", default="out_accel")
    ap.addargument("--mode", choices=["counts","mg"], default="counts")
    ap.addargument("--algo", choices=["tolerant60","strict60","choi90"], default="tolerant60")
    ap.addargument("--njobs", type=int, default=max(1, os.cpu_count()-1))
    ap.addargument("--start", default="07:00")
    ap.addargument("--end", default="23:00")
    ap.addargument("--debug", action="store_true", default=True)
    ap.addargument("--debug-max", type=int, default=6)
    ap.addargument("--verbose", action="store_true", default=False)
    ap.addargument("--cache", action="store_true", default=False)
    # cutpoints
    ap.addargument("--sed", type=float, default=99)
    ap.addargument("--light", type=float, default=2019)
    ap.addargument("--mod", type=float, default=5998)
    ap.addargument("--vig", type=float, default=5999)
    # nonwear params (minutes)
    ap.addargument("--choi-min", type=int, default=90)
    ap.addargument("--choi-spike", type=int, default=2)
    ap.addargument("--choi-flank", type=int, default=30)
    ap.addargument("--nw60-min", type=int, default=60)
    ap.addargument("--nw60-spike", type=int, default=2)
    args = ap.parse_args()

    if args.gui:
        import gui  # lance Tkinter
        return

    def _t(s):
        h, m = map(int, s.split(":")); return time(h, m)

    run_batch(
        input_dir=args.input, output_dir=args.output,
        mode=args.mode, nonwear_algo=args.algo, n_jobs=args.njobs,
        keep_start=_t(args.start), keep_end=_t(args.end),
        debug_enabled=args.debug, debug_max_plots=args.debug_max,
        verbose_info=args.verbose, use_parquet_cache=args.cache,
        nonwear_params=dict(
            choi_min=args.choi_min, choi_spike=args.choi_spike, choi_flank=args.choi_flank,
            nw60_min=args.nw60_min, nw60_spike=args.nw60_spike
        ),
        cutpoints=Cutpoints(args.sed, args.light, args.mod, args.vig),
    )

if __name__ == "__main__":
    main()