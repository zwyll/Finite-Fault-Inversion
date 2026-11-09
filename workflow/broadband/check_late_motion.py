#!/usr/bin/env python3
"""Late-motion / CPML health check for Hercules station outputs.

For every station.N (cols: t, ux, uy, uz, vx, vy, vz) it computes, on the velocity norm |v|:
  peak        = max |v| over the whole record
  late/peak   = max |v| in the last LATE s divided by peak
  growth      = rms(|v|) in the last 10 s / rms(|v|) in the 10 s before that
A receiver is flagged "growing" when growth > GROW_THR and late/peak > LATE_THR (same spirit as the
1 Hz CPML test in hercules_gf/README.md: 0 growing receivers, max late/peak 2.3 %).
Optionally the same is done after a band-pass (e.g. 1-2 Hz, the band new to the 2 Hz run).

usage: python check_late_motion.py --stations DIR [--ref DIR] [--band 1 2] [--late 20] [--fig out.png]
"""
import argparse, glob, os, re
import numpy as np

def load(d):
    files = sorted(glob.glob(os.path.join(d, "station.[0-9]*")),
                   key=lambda f: int(re.search(r"station\.(\d+)$", f).group(1)))
    out = {}
    for f in files:
        a = np.loadtxt(f, comments="#")
        if a.ndim != 2 or a.shape[0] < 10:
            continue
        out[int(re.search(r"station\.(\d+)$", f).group(1))] = (a[:, 0], a[:, 4:7])
    return out

def bandpass(v, dt, f1, f2):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [f1, f2], btype="band", fs=1.0 / dt, output="sos")
    return sosfiltfilt(sos, v, axis=0)

def metrics(t, v, late, band):
    dt = t[1] - t[0]
    if band:
        v = bandpass(v, dt, *band)
    n = np.linalg.norm(v, axis=1)
    peak = n.max()
    t_end = t[-1]
    m_late = n[t >= t_end - late].max()
    w2 = n[t >= t_end - 10.0]
    w1 = n[(t >= t_end - 20.0) & (t < t_end - 10.0)]
    rms = lambda x: float(np.sqrt(np.mean(x ** 2))) if x.size else np.nan
    growth = rms(w2) / rms(w1) if rms(w1) > 0 else np.nan
    return peak, m_late / peak if peak > 0 else np.nan, growth, n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", required=True)
    ap.add_argument("--ref", help="reference station dir (e.g. the 1 Hz run) for side-by-side numbers")
    ap.add_argument("--band", nargs=2, type=float, metavar=("F1", "F2"))
    ap.add_argument("--late", type=float, default=20.0)
    ap.add_argument("--grow-thr", type=float, default=1.3)
    ap.add_argument("--late-thr", type=float, default=0.03)
    ap.add_argument("--fig")
    ap.add_argument("--nfig", type=int, default=8)
    a = ap.parse_args()

    S = load(a.stations)
    R = load(a.ref) if a.ref else {}
    label = f"band {a.band[0]}-{a.band[1]} Hz" if a.band else "broadband"
    rows = []
    for i, (t, v) in S.items():
        pk, lp, gr, env = metrics(t, v, a.late, a.band)
        rpk = rlp = rgr = np.nan
        if i in R:
            rpk, rlp, rgr, _ = metrics(R[i][0], R[i][1], a.late, a.band)
        rows.append((i, pk, lp, gr, rpk, rlp, rgr, t[-1]))
    rows.sort()
    lp = np.array([r[2] for r in rows]); gr = np.array([r[3] for r in rows])
    growing = [r[0] for r in rows if r[3] > a.grow_thr and r[2] > a.late_thr]
    print(f"{a.stations}: {len(rows)} stations, record length {rows[0][7]:.1f} s, {label}")
    print(f"  late({a.late:.0f} s)/peak: median {np.nanmedian(lp)*100:.2f} %, max {np.nanmax(lp)*100:.2f} % (station {rows[int(np.nanargmax(lp))][0]})")
    print(f"  growth rms(last 10 s)/rms(previous 10 s): median {np.nanmedian(gr):.2f}, max {np.nanmax(gr):.2f} (station {rows[int(np.nanargmax(gr))][0]})")
    print(f"  growing receivers (growth > {a.grow_thr}, late/peak > {a.late_thr*100:.0f} %): {len(growing)} {growing}")
    if R:
        rlp = np.array([r[5] for r in rows]); rgr = np.array([r[6] for r in rows])
        print(f"  reference {a.ref}: late/peak median {np.nanmedian(rlp)*100:.2f} %, max {np.nanmax(rlp)*100:.2f} %; growth median {np.nanmedian(rgr):.2f}, max {np.nanmax(rgr):.2f}")
        pr = np.array([r[1] / r[4] for r in rows if np.isfinite(r[4]) and r[4] > 0])
        print(f"  peak |v| ratio run/ref: median {np.median(pr):.3f}, range {pr.min():.3f}-{pr.max():.3f}")
        # late-window rms ratio run/ref (same band): a PML problem shows up here even when the peak ratio is ~1
        lr = []
        for i, (t, v) in S.items():
            if i not in R:
                continue
            tr, vr = R[i]
            dt, dtr = t[1] - t[0], tr[1] - tr[0]
            vv = bandpass(v, dt, *a.band) if a.band else v
            vvr = bandpass(vr, dtr, *a.band) if a.band else vr
            n, nr = np.linalg.norm(vv, axis=1), np.linalg.norm(vvr, axis=1)
            w, wr = n[t >= t[-1] - a.late], nr[tr >= tr[-1] - a.late]
            if wr.size and np.sqrt(np.mean(wr ** 2)) > 0:
                lr.append((i, float(np.sqrt(np.mean(w ** 2)) / np.sqrt(np.mean(wr ** 2)))))
        lrv = np.array([x[1] for x in lr])
        worst = sorted(lr, key=lambda x: -x[1])[:5]
        print(f"  late({a.late:.0f} s) rms ratio run/ref: median {np.median(lrv):.3f}, max {lrv.max():.3f}; worst: "
              + ", ".join(f"sta {i} {r:.2f}" for i, r in worst))
    print("  worst 10 by late/peak:  sta  peak(m/s)  late/peak%  growth" + ("   ref: late/peak%  growth" if R else ""))
    for r in sorted(rows, key=lambda r: -r[2])[:10]:
        line = f"    {r[0]:4d}  {r[1]:9.4f}  {r[2]*100:9.2f}  {r[3]:6.2f}"
        if R and np.isfinite(r[5]):
            line += f"        {r[5]*100:9.2f}  {r[6]:6.2f}"
        print(line)

    if a.fig:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        worst = [r[0] for r in sorted(rows, key=lambda r: -r[2])[: a.nfig]]
        fig, axes = plt.subplots(len(worst), 1, figsize=(11, 1.6 * len(worst) + 1), sharex=True)
        for ax, i in zip(np.atleast_1d(axes), worst):
            t, v = S[i]
            _, lpv, grv, env = metrics(t, v, a.late, a.band)
            ax.semilogy(t, np.maximum(env, env.max() * 1e-5), lw=0.6, label=f"this run  late/peak {lpv*100:.1f} %  growth {grv:.2f}")
            if i in R:
                tr, vr = R[i]
                _, rl, rg, envr = metrics(tr, vr, a.late, a.band)
                ax.semilogy(tr, np.maximum(envr, envr.max() * 1e-5), lw=0.6, alpha=0.7, label=f"reference  late/peak {rl*100:.1f} %  growth {rg:.2f}")
            ax.axvspan(t[-1] - a.late, t[-1], color="0.9")
            ax.set_ylabel(f"sta {i}\n|v| m/s", fontsize=8)
            ax.legend(fontsize=7, loc="upper right")
        np.atleast_1d(axes)[-1].set_xlabel("time (s)")
        fig.suptitle(f"|v| envelopes, worst {len(worst)} stations by late/peak ({label}); grey = last {a.late:.0f} s")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(a.fig, dpi=130)
        print("  figure:", a.fig)

if __name__ == "__main__":
    main()
