#!/usr/bin/env python
"""Apply the aftershock-derived station/component site terms (site_terms_0422.npz, relative to the network-median
horizontal) to a mainshock Hercules run (compare_<tag>_traces.npz) band by band and re-score FAS H / Z, PGV H and the
station-to-station scatter.  python apply_site_terms.py --traces ../broadband/compare_bb2_r16_rs05_dx05_traces.npz"""
import argparse, os, json, numpy as np
from scipy.signal import butter, sosfiltfilt
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--traces", required=True); ap.add_argument("--terms", default=os.path.join(HERE, "site_terms_0422.npz"))
a = ap.parse_args()
Z = np.load(a.traces, allow_pickle=True); v = Z["v_hercules"].astype(float); o = Z["obs"].astype(float); dt = float(Z["dt"]); used = list(Z["used"]); names = [str(s) for s in Z["stations"]]
S = np.load(a.terms, allow_pickle=True); T = S["T"]; tn = [str(s) for s in S["stations"]]; bands = [tuple(b) for b in S["bands"]]
assert tn == names
n = int(100 / dt)
def fas(x, dt, lo, hi):
    f = np.fft.rfftfreq(x.shape[-1], dt); m = (f >= lo) & (f <= hi); return np.abs(np.fft.rfft(x, axis=-1))[..., m]
def gm(x): return float(np.exp(np.nanmedian(np.log(x))))
rows = []
print("| band | FAS H | FAS Z | Z/H | PGV H | station log-std H | log-std Z |  (before -> after applying the site terms; 'anchored': horizontals rescaled so the median Z/H term is absorbed by H instead of Z) |")
print("|---|---|---|---|---|---|---|---|")
for ib, (lo, hi) in enumerate(bands):
    sos = butter(4, [lo, hi], btype="bandpass", fs=1 / dt, output="sos")
    res = {}
    for mode in ("before", "after", "anchored"):
        fh, fz, ph, lh, lz = [], [], [], [], []
        for i in used:
            if not np.all(np.isfinite(T[i, :, ib])): continue
            sb = sosfiltfilt(sos, v[i, :, :n], axis=-1); ob = sosfiltfilt(sos, o[i, :, :n], axis=-1)
            if mode == "after":
                sb = sb * T[i, :, ib][:, None]
            elif mode == "anchored":
                tz = np.nanmedian(T[:, 2, ib])          # move the median vertical correction onto the horizontals (keep Z as reference)
                sb = sb * (T[i, :, ib] / tz)[:, None]
            rh = gm(fas(sb[:2], dt, lo, hi) / np.maximum(fas(ob[:2], dt, lo, hi), 1e-30)); rz = gm(fas(sb[2:], dt, lo, hi) / np.maximum(fas(ob[2:], dt, lo, hi), 1e-30))
            fh.append(rh); fz.append(rz); ph.append(np.sqrt(np.abs(sb[0]).max() * np.abs(sb[1]).max()) / np.sqrt(np.abs(ob[0]).max() * np.abs(ob[1]).max()))
        fh, fz, ph = np.array(fh), np.array(fz), np.array(ph)
        res[mode] = (gm(fh), gm(fz), gm(fz) / gm(fh), gm(ph), float(np.std(np.log(fh))), float(np.std(np.log(fz))), len(fh))
    r = res
    print(f"| {lo:g}-{hi:g} Hz (n {r['before'][6]}) | " + " | ".join(f"{r['before'][k]:.2f} -> {r['after'][k]:.2f} (anch. {r['anchored'][k]:.2f})" for k in range(6)) + " |")
    rows.append({"band": f"{lo:g}-{hi:g}", **{m: dict(zip(("fas_h", "fas_z", "zh", "pgv_h", "logstd_h", "logstd_z", "n"), r[m])) for m in r}})
json.dump(rows, open(os.path.join(HERE, "apply_site_terms_" + os.path.basename(a.traces).replace("compare_", "").replace("_traces.npz", "") + ".json"), "w"), indent=1)
