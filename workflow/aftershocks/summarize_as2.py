#!/usr/bin/env python
"""Table + figure for the Hercules 2 Hz point-source aftershock runs (compare_<event>_h2.json) vs the mainshock run."""
import json, csv, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
ev = {r["event"]: r for r in csv.DictReader(open(os.path.join(HERE, "events_0422.csv")))}
bands = ["0.05-0.25", "0.25-0.5", "0.5-1", "1-2"]
tags = ["20240422182652", "20240422183248", "20240423000405", "20240422141124"]
print("| event (UTC) | Mww | LF: n(cc>0.5), origin s, misloc km, resid rms s | " + " | ".join(f"FAS H / Z {b}" for b in bands) + " | " + " | ".join(f"Z/H {b}" for b in bands) + " | " + " | ".join(f"dur {b}" for b in bands) + " |")
print("|---|---|---|" + "---|" * (3 * len(bands)))
rows = []
for t in tags:
    S = json.load(open(os.path.join(HERE, f"compare_{t}_h2.json")))["summary"]; lf = S["0.05-0.25"]
    tt = f"{lf['n_used']}, {lf['origin_shift_s']:+.1f}, ({lf['mislocation_km_E_N'][0]:+.0f} E {lf['mislocation_km_E_N'][1]:+.0f} N), {lf['shift_rms_resid_s']:.2f}" if "origin_shift_s" in lf else f"{lf.get('n_used', 0)}"
    zh = [S[b]["fas_z_median_all"] / S[b]["fas_h_median_all"] for b in bands]; dur = [S[b]["dur_ratio_median_all"] for b in bands]
    rows.append((t, zh, dur))
    print(f"| {ev[t]['origin_utc'][5:16]} | {ev[t]['Mww']} | {tt} | " + " | ".join(f"{S[b]['fas_h_median_all']:.2f} / {S[b]['fas_z_median_all']:.2f}" for b in bands) + " | " + " | ".join(f"{x:.2f}" for x in zh) + " | " + " | ".join(f"{x:.2f}" for x in dur) + " |")
ms = json.load(open(os.path.join(HERE, "..", "broadband", "compare_bb2_r16_rs05_dx05.json")))["summary"]
ms_zh = [ms[b + "|all"]["fas_ratio_z_median"] / ms[b + "|all"]["fas_ratio_h_median"] for b in bands]; ms_dur = [ms[b + "|all"]["dur_ratio_median"] for b in bands]
print("| mainshock bb2_r16_rs05_dx05 | 7.4 | cc 0.46 | - | - | - | - | " + " | ".join(f"{x:.2f}" for x in ms_zh) + " | " + " | ".join(f"{x:.2f}" for x in ms_dur) + " |")
fig, axes = plt.subplots(1, 2, figsize=(11, 4)); x = np.arange(len(bands))
for t, zh, dur in rows:
    lab = f"{t[4:6]}-{t[6:8]} {t[8:10]}:{t[10:12]} Mw {ev[t]['Mww']}"
    axes[0].plot(x, zh, "o-", lw=1.6, label=lab); axes[1].plot(x, dur, "o-", lw=1.6, label=lab)
axes[0].plot(x, ms_zh, "ks--", lw=2.2, label="mainshock finite-fault run"); axes[1].plot(x, ms_dur, "ks--", lw=2.2, label="mainshock finite-fault run")
for ax, t in zip(axes, ("vertical / horizontal FAS ratio of (synthetic / observed)", "5-95 % duration ratio synthetic / observed")):
    ax.set_xticks(x); ax.set_xticklabels(bands); ax.set_xlabel("band [Hz]"); ax.axhline(1, color="k", lw=0.6); ax.set_yscale("log"); ax.set_title(t, fontsize=9); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7)
fig.suptitle("Hercules 2 Hz point-source runs at the CWA hypocentres (4 aftershocks) vs the mainshock finite-fault run", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "aftershocks_hercules2hz_summary.png"), dpi=130); print("wrote aftershocks_hercules2hz_summary.png")
