#!/usr/bin/env python
"""Path duration vs source position in the 3-D model: impulsive (1 s Liu) point sources at selected coarse patches,
synthesised with the 1 Hz reciprocity kernels, 0.5-1 Hz station envelopes -> median 5-95 % duration, t5/t95 and the
late/peak envelope ratio. Compared with the observed 18:26 aftershock (shallow, south) as reference."""
import os, sys, json, numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert, fftconvolve
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the inversion workspace; this script is in <workspace>/broadband
sys.path.insert(0, root + "/broadband"); from gen_rupture import liu_stf
m = json.load(open(f"{root}/runs_v2/run16_smear/d_smear7/kernel_manifest.json")); ns, nc, nt, dt = m["n_stations"], m["n_components"], m["n_points"], m["dt_s"]
G = np.load(f"{root}/kernels_v2/usgs/green_functions_matrix_1hz.npy", mmap_mode="r")
fm = np.loadtxt(f"{root}/runs_v2/run16_smear/d_smear7/fault_model.txt", skiprows=14)   # index lon lat depth ix iy
O = np.load(f"{root}/broadband/compare_bb2_r16_rs05_dx05_traces.npz"); used = O["used"]
tl, s = liu_stf(1.0, dt); s /= np.sum(s) * dt
def bp(x, f1, f2):
    sos = butter(4, [f1, f2], btype="band", fs=1 / dt, output="sos"); return sosfiltfilt(sos, x, axis=-1)
def stats(v, f1, f2):
    x = bp(v[used], f1, f2); e = np.sqrt(np.sum(np.abs(hilbert(x, axis=-1)) ** 2, axis=1)); k = int(2 / dt); e = np.array([np.convolve(q, np.ones(k) / k, "same") for q in e])
    t = np.arange(nt) * dt; out = []
    for xi, ei in zip(x, e):
        c = np.cumsum(np.sum(xi ** 2, 0)); c /= c[-1]; i5, i95 = np.searchsorted(c, .05), np.searchsorted(c, .95); ip = ei.argmax()
        late = ei[ip + int(30 / dt)] / ei[ip] if ip + int(30 / dt) < nt else np.nan
        out.append((t[i5], t[i95], (i95 - i5) * dt, late))
    out = np.array(out); return np.nanmedian(out, 0)
# selected patches (ix, iy 1-based): hypocentre row, shallow, asperity, deep, NE, SW
sel = [(5, 6, "hypocentre patch"), (5, 2, "shallow above hypocentre (row 2)"), (9, 4, "asperity, row 4 (z~24 km)"), (9, 7, "asperity, row 7 (z~42 km)"),
       (7, 10, "deep, row 10 (z~60 km)"), (7, 13, "deep, row 13 (z~78 km)"), (13, 3, "NE end, row 3"), (13, 7, "NE end, row 7"), (2, 4, "SW end, row 4"), (2, 8, "SW end, row 8")]
print(f"{'patch':36s} {'depth':>6s} | 0.5-1 Hz: t5   t95   dur  late30/peak | 0.25-0.5 Hz: dur")
for ix, iy, lab in sel:
    p = (iy - 1) * 15 + (ix - 1); dep = fm[p, 3]
    v = np.zeros(ns * nc * nt)
    for mech, w in ((0, np.cos(np.radians(84))), (1, np.sin(np.radians(84)))):
        col = np.asarray(G[:, 2 * p + mech]).reshape(ns * nc, nt); v += w * fftconvolve(col, s[None, :], mode="full", axes=1)[:, :nt].ravel()
    v = v.reshape(ns, nc, nt); a = stats(v, 0.5, 1.0); b = stats(v, 0.25, 0.5)
    print(f"{lab:36s} {dep:6.1f} | {a[0]:5.0f} {a[1]:5.0f} {a[2]:5.0f}   {a[3]:5.2f}      | {b[2]:5.0f}")
# reference: Hercules 18:26 point source synthetic and observed (5 s triangle, shallow south)
H = np.load(f"{root}/broadband/compare_as2_0422_1826_traces.npz")
for fld, lab in (("v_hercules", "18:26 point source, Hercules synthetic"), ("obs", "18:26 point source, OBSERVED")):
    a = stats(H[fld], 0.5, 1.0); b = stats(H[fld], 0.25, 0.5); print(f"{lab:36s} {'9.2':>6s} | {a[0]:5.0f} {a[1]:5.0f} {a[2]:5.0f}   {a[3]:5.2f}      | {b[2]:5.0f}")
a = stats(O["obs"], 0.5, 1.0); b = stats(O["obs"], 0.25, 0.5); print(f"{'mainshock OBSERVED':36s} {'':>6s} | {a[0]:5.0f} {a[1]:5.0f} {a[2]:5.0f}   {a[3]:5.2f}      | {b[2]:5.0f}")
