#!/usr/bin/env python
"""Table + figure over the 2024-04-22/23 aftershock comparisons (compare_<event>.json): receiver offset from the CWA
hypocentre, travel-time residuals, horizontal/vertical FAS ratios, Z/H and duration ratios per band, with the mainshock
(bb2_r16_rs05_dx05, component-separated metrics) for reference."""
import json, csv, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
ev = list(csv.DictReader(open(os.path.join(HERE, "events_0422.csv"))))
pick = json.load(open(os.path.join(HERE, "receiver_pick_0422.json")))["pick"]
rec = {r["receiver_index"]: r for r in csv.DictReader(open(os.path.join(HERE, "receivers_v2.csv")))}
bands = ["0.05-0.25", "0.25-0.5", "0.5-1"]
rows = []
print("| event (UTC) | Mww | receiver: horiz / depth offset km | LF n(cc>0.5), resid rms s | " + " | ".join(f"FAS H / Z {b}" for b in bands) + " | " + " | ".join(f"Z/H {b}" for b in bands) + " | " + " | ".join(f"dur {b}" for b in bands) + " |")
print("|---|---|---|---|" + "---|" * (3 * len(bands)))
for e in ev:
    tag = e["event"]; f = os.path.join(HERE, f"compare_{tag}.json")
    if not os.path.exists(f): continue
    S = json.load(open(f))["summary"]; r = rec[str(pick[tag][0])]
    la, lo, dp = float(e["lat"]), float(e["lon"]), float(e["depth_km"])
    dh = np.hypot((float(r["lat"]) - la) * 111.2, (float(r["lon"]) - lo) * 111.2 * np.cos(np.radians(la))); dz = float(r["depth_m_sea_level"]) / 1e3 - dp
    lf = S["0.05-0.25"]
    tt = f"{lf.get('n_used', 0)}, {lf['shift_rms_resid_s']:.2f}" if "shift_rms_resid_s" in lf else f"{lf.get('n_used', 0)}, -"
    fas = [f"{S[b]['fas_h_median_all']:.2f} / {S[b]['fas_z_median_all']:.2f}" for b in bands]
    zh = [S[b]["fas_z_median_all"] / S[b]["fas_h_median_all"] for b in bands]
    dur = [S[b]["dur_ratio_median_all"] for b in bands]
    rows.append((tag, zh, dur, dh, dz))
    print(f"| {e['origin_utc'][5:16]} | {e['Mww']} | rec {pick[tag][0]}: {dh:.1f} / {dz:+.1f} | {tt} | " + " | ".join(fas) + " | " + " | ".join(f"{x:.2f}" for x in zh) + " | " + " | ".join(f"{x:.2f}" for x in dur) + " |")
# mainshock reference (component-separated metrics of the recommended 2 Hz source)
ms = json.load(open(os.path.join(HERE, "..", "broadband", "compare_bb2_r16_rs05_dx05.json")))["summary"]
ms_zh = [ms[b + "|all"]["fas_ratio_z_median"] / ms[b + "|all"]["fas_ratio_h_median"] for b in bands + ["1-2"]]
ms_dur = [ms[b + "|all"]["dur_ratio_median"] for b in bands + ["1-2"]]
print(f"| mainshock bb2_r16_rs05_dx05 | 7.4 | finite fault | cc 0.46 | - | - | - | " + " | ".join(f"{x:.2f}" for x in ms_zh[:3]) + f" (1-2 Hz {ms_zh[3]:.2f}) | " + " | ".join(f"{x:.2f}" for x in ms_dur[:3]) + f" (1-2 Hz {ms_dur[3]:.2f}) |")
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
x = np.arange(len(bands) + 1); labels = bands + ["1-2"]
for tag, zh, dur, dh, dz in rows:
    lw = 2.2 if dh < 2.5 else 1.0; al = 1.0 if dh < 2.5 else 0.45
    axes[0].plot(x[:3], zh, "o-", lw=lw, alpha=al, label=f"{tag[4:6]}-{tag[6:8]} {tag[8:10]}:{tag[10:12]} (rec {dh:.0f} km off)")
    axes[1].plot(x[:3], dur, "o-", lw=lw, alpha=al)
axes[0].plot(x, ms_zh, "ks--", lw=2, label="mainshock (2 Hz run, rise x0.5, 0.5 km)"); axes[1].plot(x, ms_dur, "ks--", lw=2, label="mainshock")
for ax, t in zip(axes, ("vertical / horizontal FAS ratio of (synthetic / observed)", "5-95 % duration ratio synthetic / observed")):
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_xlabel("band [Hz]"); ax.axhline(1, color="k", lw=0.6); ax.set_yscale("log"); ax.set_title(t, fontsize=9); ax.grid(alpha=0.3, which="both")
axes[0].legend(fontsize=6.5); axes[1].legend(fontsize=7)
fig.suptitle("Aftershock point-source tests (1 Hz reciprocal GFs) vs the mainshock finite-fault run", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "aftershocks_0422_summary.png"), dpi=130); print("wrote aftershocks_0422_summary.png")
