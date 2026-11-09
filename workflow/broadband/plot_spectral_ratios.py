#!/usr/bin/env python
"""Median synthetic/observed FAS ratio vs frequency for several cases (from spectral_ratio_<case>.json)."""
import json, sys, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
cases = sys.argv[1:]
fig, ax = plt.subplots(figsize=(9, 5))
for c in cases:
    f = f"spectral_ratio_{c}.json"
    if not os.path.exists(f): continue
    d = json.load(open(f)); ax.semilogx(d["fc"], d["median_ratio"], marker="o", ms=3, lw=1.2, label=c)
ax.axhline(1, color="k", lw=0.8); ax.axvspan(2.0, 3.0, color="0.92"); ax.axvline(0.25, color="0.6", ls=":", lw=0.8)
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("median FAS ratio synthetic / observed (74 stations, 0-100 s)")
ax.set_ylim(0.2, 3.5); ax.set_yscale("log"); ax.set_yticks([0.25, 0.5, 1, 2, 3]); ax.set_yticklabels(["0.25", "0.5", "1", "2", "3"])
ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
ax.set_title("2 Hz Hercules runs vs data (grey: above fmax 2 Hz; dotted: inversion band edge 0.25 Hz)", fontsize=10)
fig.tight_layout(); out = "spectral_ratios_bb2.png"; fig.savefig(out, dpi=130); print("wrote", out)
