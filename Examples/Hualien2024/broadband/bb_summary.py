#!/usr/bin/env python
"""Summary figure of all Hercules 1 Hz broadband runs: median FAS / PGV / duration ratio (syn/obs) per band, from compare_bb_<tag>.json.
   python bb_summary.py [tags...]   (default: every compare_bb_*.json in this directory, in file order given)"""
import glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
tags = sys.argv[1:] or [os.path.basename(f)[len("compare_"):-5] for f in sorted(glob.glob(os.path.join(HERE, "compare_*.json")), key=os.path.getmtime)]
runs = {t: json.load(open(os.path.join(HERE, f"compare_{t}.json")))["summary"] for t in tags}
bands = [k.split("|")[0] for k in next(iter(runs.values())) if k.endswith("|all")]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, m in zip(axes, ("fas_ratio", "pgv_ratio", "dur_ratio")):
    for i, t in enumerate(tags):
        v = [runs[t][f"{b}|all"].get(m + "_median", np.nan) for b in bands]
        ax.plot(range(len(bands)), v, "o-", label=t, lw=1.5 if t == tags[-1] else 1)
    ax.axhline(1, color="k", lw=0.7); ax.set_yscale("log"); ax.set_ylim(0.25, 2.5)
    ax.set_xticks(range(len(bands))); ax.set_xticklabels(bands); ax.set_xlabel("band [Hz]"); ax.set_title(f"median station {m.replace('_', ' ')} syn/obs", fontsize=10)
axes[0].legend(fontsize=8)
fig.suptitle("Hercules 1 Hz runs of generated ruptures vs 74-station data", fontsize=11); fig.tight_layout()
fig.savefig(os.path.join(HERE, "bb_summary.png"), dpi=120); print("tags:", tags); print("wrote bb_summary.png")
for t in tags:
    print(f"{t:>8}: " + " | ".join(f"{b}: FAS {runs[t][b + '|all']['fas_ratio_median']:.2f} PGV {runs[t][b + '|all']['pgv_ratio_median']:.2f}" for b in bands))
