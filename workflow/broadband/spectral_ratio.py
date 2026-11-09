#!/usr/bin/env python
"""Smoothed FAS ratio synthetic/observed as a function of frequency, per station and summarised,
from a compare_bb *_traces.npz (v_hercules, obs, stations, used; dt 0.015 s, 0-100 s window).
Fits ln(ratio) = a + b f over FMIN-FMAX (b = -pi*kappa_eff) overall and for near/far groups, and the
distance dependence of ln(ratio) in 1-2 Hz (slope -> apparent extra 1/Q)."""
import argparse, csv, json, os, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("traces"); ap.add_argument("--tag", required=True)
ap.add_argument("--fmin", type=float, default=0.3); ap.add_argument("--fmax", type=float, default=2.0)
ap.add_argument("--stations-csv", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "hercules_gf", "build_v2", "stations.csv"))
a = ap.parse_args()
d = np.load(a.traces, allow_pickle=True)
print("keys:", list(d.keys()))
vh, ob, sta = d["v_hercules"], d["obs"], [str(s) for s in d["stations"]]
used = d["used"] if "used" in d else np.arange(len(sta))
dt = float(d["dt"]) if "dt" in d else 0.015
st = {r["name"]: r for r in csv.DictReader(open(a.stations_csv))}
hyp = (23.819, 121.562)
dist = np.array([np.hypot((float(st[s]["lat"]) - hyp[0]) * 111.2, (float(st[s]["lon"]) - hyp[1]) * 111.2 * np.cos(np.radians(hyp[0]))) for s in sta])
n = vh.shape[-1]; f = np.fft.rfftfreq(n, dt)
def fas(v):  # vector FAS, 3 comps -> sqrt(sum |F|^2)
    F = np.fft.rfft(v, axis=-1); return np.sqrt((np.abs(F) ** 2).sum(axis=0))
# log-spaced bins
edges = np.geomspace(0.1, 3.0, 25); fc = np.sqrt(edges[1:] * edges[:-1])
R = []
for i in used:
    rs, ro = fas(vh[i]), fas(ob[i])
    r = np.array([np.log(rs[(f >= lo) & (f < hi)].mean() / ro[(f >= lo) & (f < hi)].mean()) for lo, hi in zip(edges[:-1], edges[1:])])
    R.append(r)
R = np.array(R); du = dist[used]
med = np.median(R, axis=0)
print(f"{a.tag}: {len(used)} stations; median ln(syn/obs) per bin (ratio):")
for fcc, m in zip(fc, med):
    print(f"  {fcc:5.2f} Hz  {np.exp(m):5.2f}")
sel = (fc >= a.fmin) & (fc <= a.fmax)
for name, mask in [("all", np.ones(len(du), bool)), ("<60 km", du < 60), (">=60 km", du >= 60)]:
    m = np.median(R[mask], axis=0)
    b, a0 = np.polyfit(fc[sel], m[sel], 1)
    print(f"  {name:8s} n={mask.sum():2d}: ln(ratio) = {a0:.2f} + {b:.3f} f  over {a.fmin}-{a.fmax} Hz -> ratio {np.exp(a0+b*0.75):.2f} at 0.75 Hz, {np.exp(a0+b*1.5):.2f} at 1.5 Hz; kappa_eff = {-b/np.pi:.3f} s")
# distance dependence in 1-2 Hz
m12 = R[:, (fc >= 1.0) & (fc < 2.0)].mean(axis=1)
b, a0 = np.polyfit(du, m12, 1)
res = m12 - (a0 + b * du); se = np.sqrt(np.sum(res**2) / (len(du) - 2) / np.sum((du - du.mean())**2))
print(f"  1-2 Hz: ln(ratio) = {a0:.2f} + ({b:.4f} +- {se:.4f}) /km * R ; ratio at R=0: {np.exp(a0):.2f}; at 100 km: {np.exp(a0+100*b):.2f}")
for vel in (3.3,):
    f0 = 1.5
    print(f"  -> apparent extra attenuation 1/Q_x = -b*v/(pi f) = {(-b*vel/(np.pi*f0)):.5f} (v={vel} km/s, f={f0} Hz) => Q_x = {1/max(-b*vel/(np.pi*f0),1e-9):.0f}")
m51 = R[:, (fc >= 0.5) & (fc < 1.0)].mean(axis=1)
b2, a2 = np.polyfit(du, m51, 1)
print(f"  0.5-1 Hz: ln(ratio) = {a2:.2f} + {b2:.4f}/km * R ; ratio at R=0: {np.exp(a2):.2f}; at 100 km: {np.exp(a2+100*b2):.2f}")
json.dump({"fc": fc.tolist(), "median_ratio": np.exp(med).tolist(), "dist": du.tolist(), "ln_ratio_1_2": m12.tolist()}, open(f"spectral_ratio_{a.tag}.json", "w"))
