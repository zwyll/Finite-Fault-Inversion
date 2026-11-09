#!/usr/bin/env python
"""Envelope back-projection of 1-2 Hz (or any band) ground velocity onto the USGS fault plane, with S travel times from
the 3-D reciprocity kernels (kernel_traveltimes.npz, onset picks) bilinearly interpolated to a finer plane grid.
  stack S(p, t0) = (1/N) sum_i e_i(t0 + T_i(p) + c_i)^(1/nroot) ... ^nroot   (N-th root stack of peak-normalised envelopes)
Input traces: compare_<tag>_traces.npz (v_hercules / obs, (84,3,nt), dt, used).
  python backproject.py --traces ../broadband/compare_as2_0422_1826_traces.npz --field v_hercules --tag as1826_syn [--corr station_corrections.json]
Outputs bp_<tag>.npz (stack cube), bp_<tag>.png.
"""
import argparse, json, numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.interpolate import RegularGridInterpolator

def envelopes(v, dt, f1, f2, smooth, cf="env", whiten_win=10.0):
    sos = butter(4, [f1, f2], btype="band", fs=1 / dt, output="sos"); x = sosfiltfilt(sos, v, axis=-1)
    e = np.sqrt(np.sum(np.abs(hilbert(x, axis=-1)) ** 2, axis=1)); k = max(int(smooth / dt), 1)
    e = np.array([np.convolve(r, np.ones(k) / k, "same") for r in e])
    if cf == "whiten":
        # coda-whitened characteristic function: envelope / its trailing running mean - 1, clipped at 0; it responds to
        # the arrival of NEW energy and ignores the slowly decaying coda (point response ~ +-7 s instead of +-13 s)
        kw = int(whiten_win / dt); out = np.zeros_like(e)
        for i, r in enumerate(e):
            cs = np.cumsum(np.r_[0, r]); m = np.r_[np.full(kw, np.nan), (cs[kw:] - cs[:-kw]) / kw][:len(r)]
            m = np.where(np.isnan(m), max(r.max(), 1e-30), m)
            out[i] = np.maximum(r / np.maximum(m, 1e-3 * max(r.max(), 1e-30)) - 1, 0)
        e = out
    mx = e.max(1, keepdims=True); mx[mx <= 0] = 1.0
    return e / mx

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True); ap.add_argument("--field", default="obs", choices=["obs", "v_hercules"])
    ap.add_argument("--tag", required=True); ap.add_argument("--band", default="1-2"); ap.add_argument("--smooth", type=float, default=2.0)
    ap.add_argument("--nroot", type=float, default=4.0); ap.add_argument("--grid-km", type=float, default=3.5)
    ap.add_argument("--t0", default="-10,60,0.5"); ap.add_argument("--corr", default=None, help="json {station: seconds} added to predicted times")
    ap.add_argument("--tt", default="kernel_traveltimes.npz"); ap.add_argument("--pick", default="T_onset20")
    ap.add_argument("--title", default=""); ap.add_argument("--stations", default=None, help="comma list to restrict")
    ap.add_argument("--cf", default="env", choices=["env", "whiten"], help="characteristic function stacked")
    ap.add_argument("--swindow", type=float, default=None, help="zero the CF before the predicted S time minus this [s] (S-wave window, suppresses P)")
    a = ap.parse_args()
    f1, f2 = (float(v) for v in a.band.split("-"))
    D = np.load(a.traces); dt = float(D["dt"]); used = D["used"]; sta = D["stations"]
    V = D[a.field]; e_all = envelopes(V, dt, f1, f2, a.smooth, a.cf); t = np.arange(V.shape[-1]) * dt
    TT = np.load(a.tt, allow_pickle=True); T = TT[a.pick]; kst = list(TT["stations"])
    corr = json.load(open(a.corr)) if a.corr else {}
    sel = [i for i in used if (a.stations is None or sta[i] in a.stations.split(","))]
    # travel-time table on the 15x15 patch grid -> fine plane grid
    nx = ny = 15; P = 7.0
    s_c = (np.arange(nx) + 0.5) * P; w_c = (np.arange(ny) + 0.5) * P
    s_f = np.arange(a.grid_km / 2, nx * P, a.grid_km); w_f = np.arange(a.grid_km / 2, ny * P, a.grid_km)
    Sf, Wf = np.meshgrid(s_f, w_f)
    t0s = np.arange(*[float(v) for v in a.t0.split(",")])
    stack = np.zeros((len(w_f), len(s_f), len(t0s)))
    for i in sel:
        ks = kst.index(sta[i]); Tp = T[:, ks].reshape(ny, nx)          # patch (iy, ix) -> station
        f = RegularGridInterpolator((w_c, s_c), Tp, method="linear", bounds_error=False, fill_value=None)
        Ti = f(np.column_stack([Wf.ravel(), Sf.ravel()])).reshape(Wf.shape) + corr.get(sta[i], 0.0)
        # sample the station envelope at t0 + Ti for every grid point and t0
        tt = t0s[None, None, :] + Ti[:, :, None]
        ei = np.interp(tt, t, e_all[i], left=0.0, right=0.0)
        if a.swindow is not None:
            ei = np.where(tt < Ti[:, :, None] - a.swindow, 0.0, ei)      # for every candidate point: nothing before its own S arrival
        stack += ei ** (1.0 / a.nroot)
    stack = (stack / len(sel)) ** a.nroot
    np.savez(f"bp_{a.tag}.npz", cf=a.cf, swindow=(a.swindow or -1), stack=stack, s_km=s_f, w_km=w_f, t0=t0s, band=a.band, nroot=a.nroot, n_sta=len(sel), field=a.field, traces=a.traces)
    # summaries
    pk = stack.max(axis=(0, 1)); ipk = pk.argmax(); iy, ix = np.unravel_index(stack[:, :, ipk].argmax(), stack.shape[:2])
    cum = np.cumsum(pk) / pk.sum(); t5, t95 = t0s[np.searchsorted(cum, 0.05)], t0s[np.searchsorted(cum, 0.95)]
    print(f"{a.tag}: {len(sel)} stations, band {a.band}, peak stack {pk[ipk]:.3f} at t0 = {t0s[ipk]:.1f} s, s = {s_f[ix]:.0f} km, w = {w_f[iy]:.0f} km; "
          f"5-95 % of the peak-stack history: {t5:.0f}..{t95:.0f} s")
    # figure: maps in time windows + history of the maximum and its location
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    wins = [(-5, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 40), (40, 60)]
    fig, axs = plt.subplots(2, 5, figsize=(22, 8.5)); axs = axs.ravel()
    vmax = stack.max()
    for k, (ta, tb) in enumerate(wins):
        m = (t0s >= ta) & (t0s < tb); img = stack[:, :, m].max(axis=2)
        ax = axs[k]; im = ax.imshow(img, extent=[0, nx * P, ny * P, 0], cmap="magma_r", vmin=0, vmax=vmax, aspect="equal")
        ax.plot((5 - 0.5) * P, (6 - 0.5) * P, "*", color="lime", ms=12, mec="k"); ax.set_title(f"t0 = {ta}..{tb} s (max over window)", fontsize=9)
        ax.set_xlabel("along strike [km]"); ax.set_ylabel("down dip [km]")
    fig.colorbar(im, ax=axs[:8].tolist(), shrink=0.5, label="stack (N-th root, peak-normalised envelopes)")
    ax = axs[8]; ax.plot(t0s, pk, "k"); ax.fill_between(t0s, 0, pk, color="0.8"); ax.set_xlabel("source time t0 [s]"); ax.set_ylabel("max over the plane"); ax.set_title(f"peak-stack history (5-95 %: {t5:.0f}..{t95:.0f} s)", fontsize=9); ax.grid(alpha=.3)
    ax = axs[9]
    loc = [np.unravel_index(stack[:, :, j].argmax(), stack.shape[:2]) for j in range(len(t0s))]
    sl = np.array([s_f[l[1]] for l in loc]); wl = np.array([w_f[l[0]] for l in loc]); strong = pk > 0.5 * pk.max()
    sc = ax.scatter(sl[strong], wl[strong], c=t0s[strong], cmap="viridis", s=40 * (pk[strong] / pk.max()) ** 2 + 5)
    ax.plot((5 - 0.5) * P, (6 - 0.5) * P, "*", color="lime", ms=12, mec="k"); ax.set_xlim(0, nx * P); ax.set_ylim(ny * P, 0); ax.set_aspect("equal")
    fig.colorbar(sc, ax=ax, shrink=0.7, label="t0 [s]"); ax.set_title("location of the maximum vs time (where stack > 50 % of its peak)", fontsize=9); ax.set_xlabel("along strike [km]"); ax.set_ylabel("down dip [km]")
    fig.suptitle(f"{a.title or a.tag}: {a.field} {a.band} Hz {a.cf} back-projection, {len(sel)} stations, {a.nroot:.0f}th-root stack, travel times = kernel {a.pick}" + (" + station corrections" if a.corr else ""), fontsize=11)
    fig.savefig(f"bp_{a.tag}.png", dpi=100, bbox_inches="tight"); print(f"wrote bp_{a.tag}.npz/.png")

if __name__ == "__main__":
    main()
