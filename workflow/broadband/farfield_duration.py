#!/usr/bin/env python
"""Far-field S moment-rate time functions of generated ruptures (rupture.npz) in 8 take-off directions, band-passed, and their
5-95 % durations: isolates the SOURCE contribution to the station duration (no path). Also prints the median observed and
synthetic station durations of a Hercules run (compare_<tag>_traces.npz) in the same bands for reference."""
import argparse, os, sys, numpy as np
from scipy.signal import butter, sosfiltfilt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from gen_rupture import liu_stf
ap = argparse.ArgumentParser(); ap.add_argument("ruptures", nargs="+"); ap.add_argument("--beta", type=float, default=3.3)
ap.add_argument("--bands", default="0.5-1.0,1.0-2.0"); ap.add_argument("--traces", default="compare_bb2_r16_rs05_dx05_traces.npz"); a = ap.parse_args()
bands = [tuple(float(x) for x in b.split("-")) for b in a.bands.split(",")]
dt = 0.01; nt = int(80 / dt); t = np.arange(nt) * dt
dirs = [(np.radians(az), np.radians(to)) for az in (0, 90, 180, 270) for to in (60, 120)]
def dur(x, dt):
    e = np.cumsum(x ** 2) * dt; e /= e[-1]; return (np.searchsorted(e, 0.95) - np.searchsorted(e, 0.05)) * dt
for rd in a.ruptures:
    z = np.load(os.path.join(rd, "rupture.npz")); kept = z["kept"]; dx = float(z["dx_km"])
    m0 = (z["mu"] * z["slip"] * (dx * 1e3) ** 2)[kept]; t0 = z["trup"][kept]; tau = z["rise"][kept]
    strike, dip = float(z["strike"]), float(z["dip"]); s, w = z["s_km"], z["w_km"]
    sv = np.array([np.sin(np.radians(strike)), np.cos(np.radians(strike)), 0.0]); dv = np.array([np.cos(np.radians(strike)) * np.cos(np.radians(dip)), -np.sin(np.radians(strike)) * np.cos(np.radians(dip)), -np.sin(np.radians(dip))])
    S, W = np.meshgrid(s, w); r = S[kept][:, None] * sv + W[kept][:, None] * dv
    taus = np.round(tau, 2); cache = {tu: liu_stf(float(tu), dt)[1] for tu in np.unique(taus)}
    out = []
    for az, to in dirs:
        d = np.array([np.sin(to) * np.sin(az), np.sin(to) * np.cos(az), -np.cos(to)]); tt = t0 - (r @ d) / a.beta; tt -= tt.min()
        M = np.zeros(nt)
        for k in range(len(m0)):
            i0 = int(round(tt[k] / dt)); sr = cache[taus[k]]; i1 = min(nt, i0 + len(sr)); M[i0:i1] += m0[k] * sr[:i1 - i0]
        out.append([dur(sosfiltfilt(butter(4, [lo, hi], btype="bandpass", fs=1 / dt, output="sos"), M), dt) for lo, hi in bands] + [dur(M, dt)])
    out = np.array(out)
    print(f"{os.path.basename(rd):28s} source 5-95 % duration [s]: " + "  ".join(f"{lo:g}-{hi:g} Hz {np.median(out[:, j]):5.1f} (range {out[:, j].min():.0f}-{out[:, j].max():.0f})" for j, (lo, hi) in enumerate(bands)) + f"  unfiltered {np.median(out[:, -1]):.1f}")
if os.path.exists(a.traces):
    Z = np.load(a.traces, allow_pickle=True); v = Z["v_hercules"].astype(float); o = Z["obs"].astype(float); dts = float(Z["dt"]); used = list(Z["used"]); n = int(100 / dts)
    for lo, hi in bands:
        sos = butter(4, [lo, hi], btype="bandpass", fs=1 / dts, output="sos")
        ds = [dur(np.sqrt((sosfiltfilt(sos, v[i, :, :n], axis=-1) ** 2).sum(0)), dts) for i in used]; do = [dur(np.sqrt((sosfiltfilt(sos, o[i, :, :n], axis=-1) ** 2).sum(0)), dts) for i in used]
        print(f"stations ({os.path.basename(a.traces)}): {lo:g}-{hi:g} Hz median duration synthetic {np.median(ds):.1f} s, observed {np.median(do):.1f} s, ratio {np.median(np.array(ds)/np.array(do)):.2f}")
