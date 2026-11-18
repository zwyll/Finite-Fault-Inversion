"""
Build the static-GNSS inputs for sa_inversion_heatbath_GPU_MPI_v2.py from the NGL offset table:
  static_gnss_offsets.txt          name lon lat dE dN dU sE sN sU   (m)
  static_gnss_green_functions.npy  (3*n_sta, 450) Okada half-space, 1 m slip, scaled by --scale
Uncertainties: sigma_used = sqrt( max(k*sigma_NGL, floor)^2 + u_M6.4^2 ), where u_M6.4 is the predicted
static displacement of the Mw 6.5 aftershock 13 min later (GCMT 202404030011A mechanism at the USGS
hypocentre), which may or may not be inside the NGL averaging window. Also predicts the USGS model.
"""
import os, sys, argparse, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom import INV, build_static_gf, load_patches, slip_vector, to_local_km
from okada85 import okada_patch_enu

ap = argparse.ArgumentParser()
ap.add_argument("--ngl", default=os.path.join(INV, "observed/gnss/ngl_us7000m9g4_offsets.txt"))
ap.add_argument("--max-dist-km", type=float, default=150.0, help="max distance from the nearest patch centre (surface)")
ap.add_argument("--sigma-factor", type=float, default=3.0, help="inflate NGL formal sigmas by this factor")
ap.add_argument("--floor-h", type=float, default=0.005); ap.add_argument("--floor-v", type=float, default=0.010)
ap.add_argument("--scale", type=float, default=1.18, help="multiply Okada GFs (Hercules 3D / half-space ratio at TSMIP sites)")
ap.add_argument("--no-aftershock", action="store_true"); ap.add_argument("--exclude", nargs="*", default=[])
ap.add_argument("--out-dir", default=INV, help="where static_gnss_offsets.txt / static_gnss_green_functions.npy are written")
ap.add_argument("--tag", default="", help="suffix for the summary json and figure in gnss/")
ap.add_argument("--fault-model", default=None, help="fault_model-format file of the plane (default: inversion/fault_model.txt, USGS)")
ap.add_argument("--strike", type=float, default=26.0); ap.add_argument("--dip", type=float, default=58.0)
ap.add_argument("--patch-l-km", type=float, default=7.0); ap.add_argument("--patch-w-km", type=float, default=7.0)
a = ap.parse_args()

rows = [l.split() for l in open(a.ngl) if l.strip() and not l.startswith(("#", "Sta"))]
names = np.array([r[0] for r in rows]); v = np.array([[float(x) for x in r[1:]] for r in rows])
lon, lat, d, s = v[:, 0], v[:, 1], v[:, 2:5], v[:, 5:8]
P = load_patches(a.fault_model) if a.fault_model else load_patches()
oe, on = to_local_km(lon, lat); pe, pn = to_local_km(P["lon"], P["lat"])
dist = np.sqrt((oe[:, None] - pe[None]) ** 2 + (on[:, None] - pn[None]) ** 2).min(1)
keep = (dist <= a.max_dist_km) & ~np.isin(names, a.exclude)
print(f"{keep.sum()} of {len(names)} stations within {a.max_dist_km:.0f} km (excluded by name: {a.exclude})")
names, lon, lat, d, s, dist = names[keep], lon[keep], lat[keep], d[keep], s[keep], dist[keep]

# Mw 6.5 aftershock (GCMT 202404030011A: M0 6.65e18 N m, NP1 278/31/156, NP2 29/78/61; USGS hypocentre 24.1021N 121.6812E 13.9 km)
u_as = np.zeros_like(d)
if not a.no_aftershock:
    ae, an = to_local_km(121.6812, 24.1021)
    M0, mu, Lf = 6.65e18, 3.3e10, 12.0
    slip = M0 / (mu * (Lf * 1e3) ** 2)
    for strike, dip, rake in ((278, 31, 156), (29, 78, 61)):
        uss, uds = okada_patch_enu(oe[keep] if False else to_local_km(lon, lat)[0], to_local_km(lon, lat)[1], ae, an, 13.9, strike, dip, Lf, Lf)
        u = slip * (np.cos(np.radians(rake)) * uss + np.sin(np.radians(rake)) * uds)   # (3, n)
        u_as = np.maximum(u_as, np.abs(u.T))
    print(f"aftershock model: slip {slip:.2f} m on {Lf:.0f}x{Lf:.0f} km; max predicted |u| at a kept GNSS site "
          f"{u_as.max()*100:.1f} cm ({names[np.unravel_index(u_as.argmax(), u_as.shape)[0]]}); sites with any comp > 1 cm: {(u_as > 0.01).any(1).sum()}")

floor = np.array([a.floor_h, a.floor_h, a.floor_v])
sig = np.sqrt(np.maximum(a.sigma_factor * s, floor) ** 2 + u_as ** 2)

out_txt = os.path.join(a.out_dir, "static_gnss_offsets.txt")
with open(out_txt, "w") as f:
    f.write("# Static GNSS offsets for sa_inversion_heatbath_GPU_MPI_v2.py: name lon lat dE dN dU sE sN sU (m)\n")
    f.write(f"# Source observed/gnss/ngl_us7000m9g4_offsets.txt (NGL preliminary, 5-min rapid). Selection: <= {a.max_dist_km:.0f} km from fault.\n")
    f.write(f"# sigma = sqrt(max({a.sigma_factor:g} * sigma_NGL, {a.floor_h*1000:.0f} mm H / {a.floor_v*1000:.0f} mm V)^2 + u_M6.5_aftershock^2)"
            f"{' (aftershock term off)' if a.no_aftershock else ''}\n")
    for i in range(len(names)):
        f.write(f"{names[i]:5s} {lon[i]:9.4f} {lat[i]:8.4f} {d[i,0]:9.5f} {d[i,1]:9.5f} {d[i,2]:9.5f} {sig[i,0]:8.5f} {sig[i,1]:8.5f} {sig[i,2]:8.5f}\n")
print(f"wrote {out_txt}")

G = build_static_gf(lon, lat, patches=P, strike=a.strike, dip=a.dip, L=a.patch_l_km, W=a.patch_w_km) * a.scale
np.save(os.path.join(a.out_dir, "static_gnss_green_functions.npy"), G)
print(f"wrote static_gnss_green_functions.npy {G.shape} (Okada x {a.scale})")

# USGS model prediction
pred = (G @ slip_vector(P["slip"], P["rake"])).reshape(-1, 3)
w = 1.0 / sig ** 2
vr = 1.0 - np.sum(w * (d - pred) ** 2) / np.sum(w * d ** 2)
vr_unw = 1.0 - np.sum((d - pred) ** 2) / np.sum(d ** 2)
chi2 = np.sum(w * (d - pred) ** 2) / d.size
print(f"USGS model vs GNSS: weighted VR {vr*100:.1f}%, unweighted VR {vr_unw*100:.1f}%, reduced chi2 {chi2:.1f}")
for comp in range(3):
    print(f"  {'ENU'[comp]}: VR {100*(1-np.sum((d[:,comp]-pred[:,comp])**2)/np.sum(d[:,comp]**2)):.1f}%  max obs {np.abs(d[:,comp]).max()*100:.1f} cm, max pred {np.abs(pred[:,comp]).max()*100:.1f} cm")
near = dist < 60
print("near-field stations (<60 km): obs vs USGS prediction [cm]")
for i in np.argsort(-np.linalg.norm(d, axis=1)):
    if near[i]:
        print(f"  {names[i]} {dist[i]:5.1f} km  E {d[i,0]*100:6.1f}/{pred[i,0]*100:6.1f}  N {d[i,1]*100:6.1f}/{pred[i,1]*100:6.1f}  U {d[i,2]*100:6.1f}/{pred[i,2]*100:6.1f}  sig {sig[i,0]*1000:.0f}/{sig[i,1]*1000:.0f}/{sig[i,2]*1000:.0f} mm")
json.dump({"n_stations": int(len(names)), "max_dist_km": a.max_dist_km, "scale": a.scale, "sigma_factor": a.sigma_factor,
           "floor_m": [a.floor_h, a.floor_v], "usgs_weighted_vr": vr, "usgs_unweighted_vr": vr_unw, "usgs_reduced_chi2": chi2,
           "stations": names.tolist()}, open(os.path.join(INV, "gnss", f"prepare_gnss_summary{a.tag}.json"), "w"), indent=1)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(14, 7))
for ax, (comp_pred, ttl) in zip(axes, [(pred, "USGS model (Okada x %.2f)" % a.scale), (None, "")]):
    ax.plot(P["lon"].reshape(int(P['iy'].max()), int(P['ix'].max()))[0], P["lat"].reshape(int(P['iy'].max()), int(P['ix'].max()))[0], "k-", lw=2, label="fault top edge")
    ax.plot(P["lon"], P["lat"], ".", color="0.7", ms=3)
    ax.plot(121.562, 23.819, "*", color="lime", mec="k", ms=14)
    sc = 0.4 / max(np.abs(d[:, :2]).max(), 1e-3)
    ax.quiver(lon, lat, d[:, 0], d[:, 1], color="k", scale=1 / sc, scale_units="xy", angles="xy", width=0.004, label="observed horizontal")
    if comp_pred is not None:
        ax.quiver(lon, lat, pred[:, 0], pred[:, 1], color="r", scale=1 / sc, scale_units="xy", angles="xy", width=0.004, label="predicted horizontal")
        im = ax.scatter(lon, lat, c=pred[:, 2] * 100, cmap="RdBu_r", vmin=-40, vmax=40, s=60, edgecolor="k", zorder=3)
        ax.set_title(f"{ttl}\nweighted VR {vr*100:.0f}%, arrows: horizontal, colour: predicted vertical")
    else:
        im = ax.scatter(lon, lat, c=d[:, 2] * 100, cmap="RdBu_r", vmin=-40, vmax=40, s=60, edgecolor="k", zorder=3)
        ax.set_title("Observed (NGL): arrows horizontal, colour vertical [cm]")
    for i in range(len(names)):
        if dist[i] < 40: ax.text(lon[i], lat[i], names[i], fontsize=6)
    ax.quiver(120.3, 22.6, 0.2, 0, color="k", scale=1 / sc, scale_units="xy", angles="xy", width=0.004); ax.text(120.3, 22.65, "20 cm", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.7, label="vertical [cm]"); ax.set_aspect(1 / np.cos(np.radians(23.8))); ax.set_xlim(120.0, 122.2); ax.set_ylim(22.0, 25.4); ax.legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(INV, "gnss", f"gnss_usgs_check{a.tag}.png"), dpi=130); print(f"wrote gnss/gnss_usgs_check{a.tag}.png")
