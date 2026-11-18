#!/usr/bin/env python
"""
Timing check of the processed records against the kernels: for every used station the first arrival of the hypocentre-cell
kernel (P wave through the 3-D model from the hypocentre patch to the station) is compared with the first arrival in the
record (threshold on a 1-8 Hz band-passed envelope). A common offset at all distances means an origin-time / clock problem
(Hualien 2024 had 3 s); a distance-proportional one a velocity-model problem. Run inside a run directory.
  python onset_check.py [--event m71] [--threshold 0.03] [--hyp-patch-1based N]
"""
import argparse, csv, json, os
import numpy as np
from scipy.signal import butter, sosfiltfilt

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--event", default="m71"); ap.add_argument("--threshold", type=float, default=0.03)
ap.add_argument("--hyp-patch-1based", type=int, default=None); ap.add_argument("--max-t", type=float, default=60.0)
a = ap.parse_args()
man = json.load(open("kernel_manifest.json")); order = man["station_order"]; npts, dt = man["n_points"], man["dt_s"]
excl = {l.strip() for l in open("excluded_stations.txt") if l.strip()}
if a.hyp_patch_1based is None:
    for line in open("fault_model.txt"):
        if line.startswith("# hypocentre"):
            key = "M7.1" if a.event == "m71" else "M6.4"
            seg = line.split(key)[1].split(";")[0]
            a.hyp_patch_1based = int(seg.split("patch")[1].split()[0])
k = a.hyp_patch_1based - 1
print(f"hypocentre patch {a.hyp_patch_1based} (0-based {k}), threshold {a.threshold} of the peak envelope, window 0-{a.max_t:.0f} s")
G = np.load("green_functions_matrix_1hz.npy", mmap_mode="r")
d = np.loadtxt("obs_velocity_raw.txt").reshape(len(order), 3, npts)
qc = {r["station"]: r for r in csv.DictReader(open("observed/processing_qc.csv"))}
sos = butter(4, [1.0 / (0.5 / dt), 8.0 / (0.5 / dt)], btype="bandpass", output="sos")
t = np.arange(npts) * dt; nmax = int(a.max_t / dt)
rows = []
hyp = man["hypocentres"]["m71" if a.event == "m71" else "m64"]
for i, st in enumerate(order):
    if st in excl: continue
    gk = np.asarray(G[i * 3 * npts:(i + 1) * 3 * npts, 2 * k:2 * k + 2]).reshape(3, npts, 2)
    env_g = np.sqrt((gk ** 2).sum(axis=(0, 2)))[:nmax]
    env_d = np.sqrt((sosfiltfilt(sos, d[i], axis=1) ** 2).sum(axis=0))[:nmax]
    tg = t[np.argmax(env_g > a.threshold * env_g.max())]; td = t[np.argmax(env_d > a.threshold * env_d.max())]
    r = qc[st]; dist = np.hypot((float(r["lat"]) - hyp["lat"]) * 111.0, (float(r["lon"]) - hyp["lon"]) * 111.0 * np.cos(np.radians(hyp["lat"])))
    rows.append((st, dist, tg, td, td - tg))
rows.sort(key=lambda r: r[1])
print(f"{'station':10s} {'dist km':>8s} {'kernel P':>9s} {'data P':>8s} {'data-kernel':>12s}")
for st, dist, tg, td, dd in rows:
    print(f"{st:10s} {dist:8.1f} {tg:9.2f} {td:8.2f} {dd:12.2f}")
dd = np.array([r[4] for r in rows]); dist = np.array([r[1] for r in rows])
print(f"\nmedian data-kernel offset {np.median(dd):+.2f} s (mean {dd.mean():+.2f}, MAD {np.median(np.abs(dd - np.median(dd))):.2f}); "
      f"stations < 60 km: median {np.median(dd[dist < 60]):+.2f} s; slope vs distance {np.polyfit(dist, dd, 1)[0] * 100:+.2f} s per 100 km")
json.dump({"event": a.event, "hyp_patch_1based": a.hyp_patch_1based, "threshold": a.threshold, "median_offset_s": float(np.median(dd)), "mean_offset_s": float(dd.mean()),
           "rows": [dict(station=r[0], dist_km=r[1], t_kernel=r[2], t_data=r[3], diff_s=r[4]) for r in rows]}, open(f"onset_check_{a.event}.json", "w"), indent=1)
