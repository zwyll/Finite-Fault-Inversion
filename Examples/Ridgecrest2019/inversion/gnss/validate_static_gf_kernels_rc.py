"""
Check the multi-plane Okada static Green's functions against the static level of the Hercules reciprocity kernels at the
58 strong-motion stations: G_wave = dt * d/dt(displacement) for 1 m slip, so the time-sum of each kernel column is the
final displacement (mean over the last 10 s). Prints the Hercules/Okada slope per component and mechanism; the slope of
the horizontals is the --scale for prepare_gnss_rc.py (3-D model vs homogeneous half-space).
Usage: python validate_static_gf_kernels_rc.py [kernels/all]
"""
import os, sys, json, csv
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom_rc import INV, build_static_gf, load_patches, HERE

KER = sys.argv[1] if len(sys.argv) > 1 else os.path.join(INV, "kernels", "all")
man = json.load(open(os.path.join(KER, "kernel_manifest.json")))
names = man["station_order"]; n_sta = len(names); npts = man["n_points"]; dt = man["dt_s"]
st = {r["name"]: (float(r["lon"]), float(r["lat"])) for r in csv.DictReader(open(os.path.join(INV, "..", "hercules_gf", "build", "stations.csv")))}
lons = np.array([st[n][0] for n in names]); lats = np.array([st[n][1] for n in names])
print("loading waveform kernels ...", flush=True)
G = np.load(os.path.join(KER, "green_functions_matrix_1hz.npy"), mmap_mode="r")
ncol = G.shape[1]
s_herc = np.zeros((n_sta * 3, ncol)); s_end = np.zeros_like(s_herc)
k0 = int(110.0 / dt); w = np.ones(npts); w[k0:] = (npts - np.arange(k0, npts)) / (npts - k0)
for tr in range(n_sta * 3):
    blk = np.asarray(G[tr * npts:(tr + 1) * npts, :])
    s_herc[tr] = w @ blk; s_end[tr] = blk.sum(axis=0)
settle = np.abs(s_end - s_herc).max() / np.abs(s_herc).max()
print(f"max |end - last-10s-mean| / max|static| = {settle:.3f}")
P = load_patches(os.path.join(KER, "patches.csv"))
out = {}
for ref in ("local_ground", "sea_level"):
    s_ok = build_static_gf(lons, lats, P, depth_ref=ref)
    comp = np.tile(np.arange(3), n_sta)
    print(f"--- Okada patch depth reference: {ref}")
    for ci, cn in enumerate("ENU"):
        a = s_ok[comp == ci].ravel(); b = s_herc[comp == ci].ravel()
        slope = np.dot(a, b) / np.dot(a, a); cc = np.corrcoef(a, b)[0, 1]
        out[f"{ref}_{cn}"] = (float(slope), float(cc))
        print(f"  component {cn}: slope Hercules/Okada {slope:.3f}, correlation {cc:.3f}, max|Okada| {np.abs(a).max()*100:.2f} cm/m, max|Hercules| {np.abs(b).max()*100:.2f} cm/m")
    a = s_ok[comp < 2].ravel(); b = s_herc[comp < 2].ravel()
    out[f"{ref}_H"] = (float(np.dot(a, b) / np.dot(a, a)), float(np.corrcoef(a, b)[0, 1]))
    print(f"  horizontals: slope {out[f'{ref}_H'][0]:.3f}, cc {out[f'{ref}_H'][1]:.3f}")
    for mech, off in (("strike-slip", 0), ("dip-slip", 1)):
        a = s_ok[:, off::2].ravel(); b = s_herc[:, off::2].ravel()
        print(f"  {mech}: slope {np.dot(a,b)/np.dot(a,a):.3f}, correlation {np.corrcoef(a,b)[0,1]:.3f}")
    for pl in np.unique(P["plane"]):
        cols = np.repeat(P["plane"] == pl, 2)
        a = s_ok[comp < 2][:, cols].ravel(); b = s_herc[comp < 2][:, cols].ravel()
        print(f"  plane {pl} horizontals: slope {np.dot(a,b)/np.dot(a,a):.3f}, cc {np.corrcoef(a,b)[0,1]:.3f}")
    if ref == "local_ground":
        s_ok_keep = s_ok
s_ok = s_ok_keep
np.savez(os.path.join(HERE, "static_gf_validation_all.npz"), okada=s_ok, hercules=s_herc, names=names, lons=lons, lats=lats)
json.dump(out, open(os.path.join(HERE, "static_gf_validation_all.json"), "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
comp = np.tile(np.arange(3), n_sta)
for ci, cn in enumerate("ENU"):
    ax = axes[ci]; a = s_ok[comp == ci].ravel() * 100; b = s_herc[comp == ci].ravel() * 100
    ax.plot(a, b, ".", ms=2, alpha=0.4); m = max(np.abs(a).max(), np.abs(b).max())
    ax.plot([-m, m], [-m, m], "k-", lw=0.8); sl = out[f"local_ground_{cn}"][0]; ax.plot([-m, m], [-m * sl, m * sl], "r-", lw=0.8, label=f"slope {sl:.2f}")
    ax.set_xlabel("Okada half-space [cm per m slip]"); ax.set_ylabel("Hercules kernel static [cm per m slip]"); ax.set_title(f"{cn}: cc {out[f'local_ground_{cn}'][1]:.3f}"); ax.legend()
fig.suptitle("Static displacement at the 58 stations, all 408 columns (patch depth below the local ground)")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "static_gf_validation_all.png"), dpi=130); print("wrote gnss/static_gf_validation_all.png")
