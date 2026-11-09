#!/usr/bin/env python
"""Time-resolved fit of Hercules synthetics to the data: median synthetic/observed envelope ratio vs time, cumulative
energy arrival (t5/t95 and 5-95 % duration), per band, for several cases on one figure. Input: compare_<tag>_traces.npz
written by compare_bb.py (v_hercules, obs (n, 3, nt) in E/N/Up, dt, used).
  python time_resolved_fit.py --cases bb2_r16_rs05_dx05 bb2_r16_sd_dx05 --ref as2_0422_1826 --out time_resolved_sd.png
"""
import argparse
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert


def bp(x, dt, f1, f2):
    sos = butter(4, [f1, f2], btype="band", fs=1 / dt, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def env(x, dt, win=2.0):
    e = np.sqrt(np.sum(np.abs(hilbert(x, axis=-1)) ** 2, axis=0))
    n = int(win / dt)
    return np.convolve(e, np.ones(n) / n, "same")


def dur(x, dt):
    e = np.cumsum(np.sum(x ** 2, axis=0)); e /= e[-1]
    i5, i95 = np.searchsorted(e, 0.05), np.searchsorted(e, 0.95)
    return i5 * dt, i95 * dt, (i95 - i5) * dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--ref", default=None, help="point-source reference case (plotted in blue)")
    ap.add_argument("--bands", default="0.25-0.5,0.5-1.0,1.0-2.0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bands = [tuple(float(v) for v in b.split("-")) for b in a.bands.split(",")]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, len(bands), figsize=(5 * len(bands), 8))
    colors = ["r", "m", "g", "c", "y"]
    cases = list(a.cases) + ([a.ref] if a.ref else [])
    for ci, tag in enumerate(cases):
        d = np.load(f"compare_{tag}_traces.npz")
        dt = float(d["dt"]); used = d["used"]
        syn = d["v_hercules"][used]; obs = d["obs"][used]; t = np.arange(syn.shape[-1]) * dt
        col = "b" if tag == a.ref else colors[ci % len(colors)]
        for bi, (f1, f2) in enumerate(bands):
            s = bp(syn, dt, f1, f2); o = bp(obs, dt, f1, f2)
            es = np.array([env(x, dt) for x in s]); eo = np.array([env(x, dt) for x in o])
            ratio = np.exp(np.median(np.log(es / np.maximum(eo, 1e-12)), axis=0))
            eom = np.median(eo / eo.max(axis=1, keepdims=True), axis=0)
            ok = eom > 0.03
            ds = np.array([dur(x, dt) for x in s]); do = np.array([dur(x, dt) for x in o])
            ms, mo = np.median(ds, 0), np.median(do, 0)
            lab = f"{tag}: t5/t95 {ms[0]:.0f}/{ms[1]:.0f} s, dur {ms[2]:.0f} s (obs {mo[0]:.0f}/{mo[1]:.0f}, {mo[2]:.0f} s)"
            axs[0, bi].plot(t[ok], ratio[ok], col, label=lab)
            cs = np.cumsum(np.sum(s ** 2, axis=1), axis=-1); cs /= cs[:, -1:]
            co = np.cumsum(np.sum(o ** 2, axis=1), axis=-1); co /= co[:, -1:]
            axs[1, bi].plot(t, np.median(cs, 0), col, label=tag)
            if ci == 0:
                axs[1, bi].plot(t, np.median(co, 0), "k", lw=2, label="observed")
            print(f"{tag:28s} {f1}-{f2} Hz: syn t5/t95/dur {ms[0]:.0f}/{ms[1]:.0f}/{ms[2]:.0f} s, obs {mo[0]:.0f}/{mo[1]:.0f}/{mo[2]:.0f} s, "
                  f"dur ratio {np.median(ds[:, 2] / do[:, 2]):.2f}; envelope ratio at 40/60/80/100 s: " +
                  " ".join(f"{ratio[int(T / dt)]:.2f}" for T in (40, 60, 80, 100)))
    for bi, (f1, f2) in enumerate(bands):
        ax = axs[0, bi]; ax.axhline(1, color="k", lw=.8); ax.set_yscale("log"); ax.set_ylim(0.1, 10); ax.set_xlim(20, 110)
        ax.grid(alpha=.3, which="both"); ax.set_title(f"{f1}-{f2} Hz: median envelope ratio syn/obs", fontsize=9); ax.legend(fontsize=6)
        ax = axs[1, bi]; ax.set_xlim(0, 120); ax.grid(alpha=.3); ax.set_xlabel("time after origin [s]"); ax.legend(fontsize=7)
        ax.set_title("median normalised cumulative energy (3C)", fontsize=9)
    fig.tight_layout(); fig.savefig(a.out, dpi=110); print("wrote", a.out)


if __name__ == "__main__":
    main()
