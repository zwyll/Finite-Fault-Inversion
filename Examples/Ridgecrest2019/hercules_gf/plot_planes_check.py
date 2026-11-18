#!/usr/bin/env python
"""Map and section check of the generated receiver planes (build/receivers.csv) against the CFM surfaces and the hypocentres."""
import csv, json, math, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lat0, lon0 = 35.7695, -117.5993; kx = 111.2 * math.cos(math.radians(lat0)); ky = 111.2
rec = list(csv.DictReader(open(os.path.join(R, "hercules_gf", "build", "receivers.csv"))))
D = np.load(os.path.join(R, "Fault_geometry", "cfm_ridgecrest_summary.npz"))
fig, ax = plt.subplots(1, 2, figsize=(16, 7.5))
for k in {n.split("/")[0] for n in D.files}:
    if k.startswith("SNFA-LLFZ-2019"): continue
    la, lo, dp = D[k + "/lat"], D[k + "/lon"], D[k + "/depth_km"]
    ax[0].plot((lo[dp <= 1] - lon0) * kx, (la[dp <= 1] - lat0) * ky, ".", ms=1.5, color="0.5")
    ax[1].plot((lo - lon0) * kx, -dp, ".", ms=0.5, color="0.7", alpha=0.3)
cols = {"ellf_nw": "tab:blue", "ellf_se": "tab:red", "sllf": "tab:green"}
for pl, c in cols.items():
    rr = [r for r in rec if r["plane"] == pl]
    x = np.array([(float(r["lon"]) - lon0) * kx for r in rr]); y = np.array([(float(r["lat"]) - lat0) * ky for r in rr]); z = np.array([float(r["depth_m_sea_level"]) / 1e3 for r in rr])
    top = np.array([int(r["iy"]) == 1 for r in rr])
    ax[0].scatter(x[top], y[top], s=14, color=c, label=f"{pl} top row ({len(rr)} receivers)", zorder=4); ax[0].scatter(x[~top], y[~top], s=4, color=c, alpha=0.4)
    ax[1].scatter(x, -z, s=8, color=c, label=pl)
for la, lo, z, lab in ((35.7695, -117.5993, 8.0, "M7.1"), (35.7053, -117.5038, 10.5, "M6.4")):
    ax[0].plot((lo - lon0) * kx, (la - lat0) * ky, "*", ms=14, color="yellow", mec="k", zorder=6); ax[1].plot((lo - lon0) * kx, -z, "*", ms=14, color="yellow", mec="k", zorder=6)
    ax[0].annotate(lab, ((lo - lon0) * kx, (la - lat0) * ky), xytext=(6, 6), textcoords="offset points")
ax[0].set_aspect("equal"); ax[0].set_xlim(-35, 35); ax[0].set_ylim(-35, 35); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8); ax[0].set_title("Receiver planes (top row bold) vs CFM shallow vertices (grey)"); ax[0].set_xlabel("km east of M7.1 epicentre"); ax[0].set_ylabel("km north")
ax[1].set_xlim(-35, 35); ax[1].set_ylim(-16, 1); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8); ax[1].set_title("Receivers in an E-W projection vs CFM vertices"); ax[1].set_xlabel("km east"); ax[1].set_ylabel("depth below sea level (km)")
fig.tight_layout(); out = os.path.join(R, "hercules_gf", "build", "planes_check.png"); fig.savefig(out, dpi=120); print("wrote", out)
