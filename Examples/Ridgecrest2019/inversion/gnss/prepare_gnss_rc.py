"""
Build the static-GNSS inputs of sa_inversion_heatbath_GPU_MPI_v2.py for one event from the NGL 5-min offsets
(ngl_kenv_offsets.py): static_gnss_offsets.txt (name lon lat dE dN dU sE sN sU, m) and static_gnss_green_functions.npy
((3*n_sta, 2*n_patches) multi-plane Okada half-space for 1 m slip, x --scale = Hercules 3-D / half-space ratio from
validate_static_gf_kernels_rc.py). QC: stations farther than --max-dist-km from the nearest patch, with fewer than
--min-epochs 5-min epochs in either window, with a horizontal formal sigma above --max-sigma-h-mm, or named in --exclude
are dropped. sigma_used = max(--sigma-factor * sigma_NGL, floor).
Usage: python prepare_gnss_rc.py --event m71 --scale 1.1 --out-dir ../runs/prep_m71
"""
import os, sys, argparse, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom_rc import HERE, INV, build_static_gf, load_patches, to_local_km

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--event", required=True, choices=["m71", "m64"])
ap.add_argument("--ngl", default=None, help="default gnss/ngl_offsets_<event>.txt")
ap.add_argument("--patches", default=os.path.join(INV, "kernels", "all", "patches.csv"))
ap.add_argument("--max-dist-km", type=float, default=150.0)
ap.add_argument("--min-epochs", type=int, default=30)
ap.add_argument("--max-sigma-h-mm", type=float, default=5.0)
ap.add_argument("--sigma-factor", type=float, default=3.0)
ap.add_argument("--floor-h", type=float, default=0.005); ap.add_argument("--floor-v", type=float, default=0.010)
ap.add_argument("--scale", type=float, default=1.0, help="multiply the Okada GFs (Hercules 3-D / half-space ratio)")
ap.add_argument("--exclude", nargs="*", default=[])
ap.add_argument("--out-dir", required=True)
ap.add_argument("--tag", default=None)
a = ap.parse_args()
tag = a.tag if a.tag is not None else "_" + a.event
ngl = a.ngl or os.path.join(HERE, f"ngl_offsets_{a.event}.txt")
rows = [l.split() for l in open(ngl) if l.strip() and not l.startswith("#")]
names = np.array([r[0] for r in rows]); v = np.array([[float(x) for x in r[1:]] for r in rows])
lon, lat, d, s, n_pre, n_post, dist_epi = v[:, 0], v[:, 1], v[:, 2:5], v[:, 5:8], v[:, 8], v[:, 9], v[:, 10]
P = load_patches(a.patches)
oe, on = to_local_km(lon, lat); pe, pn = to_local_km(P["lon"], P["lat"])
dist = np.sqrt((oe[:, None] - pe[None]) ** 2 + (on[:, None] - pn[None]) ** 2).min(1)
reasons = {}
for i, nm in enumerate(names):
    r = []
    if dist[i] > a.max_dist_km: r.append(f"{dist[i]:.0f} km from the fault")
    if min(n_pre[i], n_post[i]) < a.min_epochs: r.append(f"epochs {n_pre[i]:.0f}/{n_post[i]:.0f}")
    if max(s[i, 0], s[i, 1]) * 1e3 > a.max_sigma_h_mm: r.append(f"sigma_H {max(s[i,0], s[i,1])*1e3:.1f} mm")
    if nm in a.exclude: r.append("excluded by name")
    if r: reasons[nm] = "; ".join(r)
keep = np.array([nm not in reasons for nm in names])
print(f"{keep.sum()} of {len(names)} stations kept; dropped: " + ", ".join(f"{k} ({v})" for k, v in reasons.items()))
names, lon, lat, d, s, dist = names[keep], lon[keep], lat[keep], d[keep], s[keep], dist[keep]
floor = np.array([a.floor_h, a.floor_h, a.floor_v])
sig = np.maximum(a.sigma_factor * s, floor)
os.makedirs(a.out_dir, exist_ok=True)
out_txt = os.path.join(a.out_dir, "static_gnss_offsets.txt")
with open(out_txt, "w") as f:
    f.write("# Static GNSS offsets for sa_inversion_heatbath_GPU_MPI_v2.py: name lon lat dE dN dU sE sN sU (m)\n")
    f.write(f"# Source {os.path.basename(ngl)} (NGL IGS14 5-min kenv, pre/post 3 h medians). Kept: <= {a.max_dist_km:.0f} km from the nearest patch, >= {a.min_epochs} epochs per window, sigma_H <= {a.max_sigma_h_mm:g} mm; dropped {sorted(reasons)}\n")
    f.write(f"# sigma = max({a.sigma_factor:g} * sigma_NGL, {a.floor_h*1000:.0f} mm H / {a.floor_v*1000:.0f} mm V)\n")
    for i in range(len(names)):
        f.write(f"{names[i]:5s} {lon[i]:10.5f} {lat[i]:9.5f} {d[i,0]:9.5f} {d[i,1]:9.5f} {d[i,2]:9.5f} {sig[i,0]:8.5f} {sig[i,1]:8.5f} {sig[i,2]:8.5f}\n")
print(f"wrote {out_txt}")
G = build_static_gf(lon, lat, P) * a.scale
np.save(os.path.join(a.out_dir, "static_gnss_green_functions.npy"), G)
print(f"wrote static_gnss_green_functions.npy {G.shape} (Okada x {a.scale}, patch depth below the local ground)")
# how much of the weighted signal is explainable at all: least-squares fit (unconstrained, only a sanity bound)
w = 1.0 / sig.reshape(-1) ** 2
Gw = G * np.sqrt(w)[:, None]; dw = d.reshape(-1) * np.sqrt(w)
coef, *_ = np.linalg.lstsq(Gw, dw, rcond=1e-3)
vr_ls = 1 - np.sum((dw - Gw @ coef) ** 2) / np.sum(dw ** 2)
print(f"unconstrained least-squares bound: weighted VR {vr_ls*100:.1f}% (sanity only)")
near = np.argsort(dist)[:12]
print("nearest stations: offsets [cm] and sigma [mm]")
for i in near:
    print(f"  {names[i]} {dist[i]:5.1f} km  E {d[i,0]*100:7.2f} N {d[i,1]*100:7.2f} U {d[i,2]*100:7.2f}  sig {sig[i,0]*1000:.0f}/{sig[i,1]*1000:.0f}/{sig[i,2]*1000:.0f}")
json.dump({"event": a.event, "n_stations": int(len(names)), "dropped": reasons, "scale": a.scale, "sigma_factor": a.sigma_factor, "floor_m": [a.floor_h, a.floor_v],
           "max_dist_km": a.max_dist_km, "lstsq_weighted_vr_bound": float(vr_ls), "stations": names.tolist()}, open(os.path.join(HERE, f"prepare_gnss_summary{tag}.json"), "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 8))
for pl in np.unique(P["plane"]):
    m = (P["plane"] == pl) & (P["iy"] == 1); ax.plot(P["lon"][m], P["lat"][m], "-", lw=2, label=f"{pl} top row")
sc = 0.3 / max(np.abs(d[:, :2]).max(), 1e-3)
ax.quiver(lon, lat, d[:, 0], d[:, 1], color="k", scale=1 / sc, scale_units="xy", angles="xy", width=0.004, label="observed horizontal")
im = ax.scatter(lon, lat, c=d[:, 2] * 100, cmap="RdBu_r", vmin=-10, vmax=10, s=50, edgecolor="k", zorder=3)
for i in range(len(names)):
    if dist[i] < 60: ax.text(lon[i], lat[i], names[i], fontsize=6)
ref = 0.2 if a.event == "m71" else 0.05
ax.quiver(-118.9, 34.6, ref, 0, color="k", scale=1 / sc, scale_units="xy", angles="xy", width=0.004); ax.text(-118.9, 34.65, f"{ref*100:.0f} cm", fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.7, label="vertical [cm]"); ax.set_aspect(1 / np.cos(np.radians(35.7))); ax.legend(fontsize=7, loc="lower left")
ax.set_title(f"{a.event}: NGL coseismic offsets, {len(names)} stations kept (dropped: {', '.join(sorted(reasons)) or 'none'})", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(HERE, f"gnss_offsets{tag}.png"), dpi=130); print(f"wrote gnss/gnss_offsets{tag}.png")
