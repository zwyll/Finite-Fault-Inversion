#!/usr/bin/env python
"""
Low-frequency consistency check of a generated fine rupture (gen_rupture.py) against the 7 km kernels.

Each fine sub-source f inside coarse patch p contributes an equivalent patch slip rate
    (a_f / A_p) * D_f * [cos(rake_f), sin(rake_f)] * liu(t - t_f; tau_f)
so the patch's effective strike-slip / dip-slip slip-rate functions are sums of shifted Liu pulses; convolving them
with the kernel columns (same FFT convention as the inversion) gives the fine model's 0.05-0.25 Hz prediction at the
74 stations without any new simulation. It is compared with (a) the coarse inverted model's own synthetic (sinusoidal
T1/T2 slip-rate functions, as forward_check.py) and (b) the data.

  cd <run dir with kernels, observed, excluded_stations.txt>; python ../../broadband/check_lf_consistency.py \
       --rupture ../../broadband/rupture_s6_dx1/rupture.npz --model run13_s6_model.txt --tag s6_dx1
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.environ.get("FFI_ENGINE_DIR") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
import sa_inversion_heatbath_GPU_MPI_v2 as sa          # noqa: E402  (the run directory provides run_config.json, kernels, data)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_rupture import liu_stf                # noqa: E402


def shifted_pulse(n_t, dt, t0, tau):
    """Liu pulse starting at t0 (fractional sample shift by linear interpolation), unit integral, length n_t."""
    t, s = liu_stf(tau, dt)
    out = np.zeros(n_t)
    k0 = int(np.floor(t0 / dt)); frac = t0 / dt - k0
    n = min(len(s), n_t - k0 - 1)
    if n <= 0:
        return out
    out[k0:k0 + n] += (1 - frac) * s[:n]
    out[k0 + 1:k0 + 1 + n] += frac * s[:n]
    return out


def shifted_sinusoidal(n_t, dt, t0, T1, T2):
    """The inversion's own slip-rate function (create_sinusoidal_stf, unit slip) shifted to start at t0."""
    s = sa.create_sinusoidal_stf(1.0, T1, T2, dt, n_t)
    s = s / max(s.sum() * dt, 1e-12)
    out = np.zeros(n_t)
    k0 = int(np.floor(t0 / dt)); frac = t0 / dt - k0
    n = n_t - k0 - 1
    out[k0:k0 + n] += (1 - frac) * s[:n]
    out[k0 + 1:k0 + 1 + n] += frac * s[:n]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rupture", required=True)
    ap.add_argument("--model", required=True, help="coarse inverted model file (for the reference synthetic)")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    t0 = time.time()
    R = np.load(a.rupture)
    slip, rake, trup, rise = R["slip"], R["rake"], R["trup"], R["rise"]
    n_sub = int(R["n_sub"]); nfy, nfx = slip.shape
    stf_kind = str(R["stf"]) if "stf" in R else "liu"
    t1f = R["t1"] if "t1" in R else None
    t2f = R["t2"] if "t2" in R else None
    ny, nx = nfy // n_sub, nfx // n_sub
    dt, n_t, N = sa.DT, sa.N_POINTS, sa.N_SUBFAULTS
    assert N == nx * ny

    # effective per-patch slip-rate functions (ss, ds)
    rate = np.zeros((N, 2, n_t))
    w = 1.0 / n_sub ** 2
    for j in range(ny):
        for i in range(nx):
            p = j * nx + i
            for jj in range(j * n_sub, (j + 1) * n_sub):
                for ii in range(i * n_sub, (i + 1) * n_sub):
                    D = slip[jj, ii]
                    if D <= 0.01:
                        continue
                    if stf_kind == "sinusoidal":
                        pulse = shifted_sinusoidal(n_t, dt, trup[jj, ii], t1f[jj, ii], t2f[jj, ii]) * (w * D)
                    else:
                        pulse = shifted_pulse(n_t, dt, trup[jj, ii], rise[jj, ii]) * (w * D)
                    rate[p, 0] += pulse * np.cos(np.radians(rake[jj, ii]))
                    rate[p, 1] += pulse * np.sin(np.radians(rake[jj, ii]))
    print(f"effective patch slip rates built in {time.time() - t0:.0f} s; patch slip from rates max {rate.sum(-1).__abs__().max() * dt:.2f} m")

    # data and kernels exactly as forward_check.py
    G = np.load(sa.GREEN_FUNCTIONS_FILE, mmap_mode="r")
    d = np.loadtxt(sa.OBSERVED_VELOCITY_FILE)
    man = json.load(open(sa.STATION_ORDER_FILE))
    excl = {ln.strip() for ln in open(sa.EXCLUDED_STATIONS_FILE) if ln.strip()}
    G, d = sa._apply_station_selection(np.asarray(G), d)
    sa._load_mu_area()
    stations = [s for s in man["station_order"] if s not in excl]
    n_sta, n_comp = sa.N_STATIONS, sa.N_COMPONENTS
    G = sa.prefilter_green_functions(G)
    d = sa.apply_filter_if_needed(d)
    print(f"G {G.shape} filtered, {n_sta} stations, {time.time() - t0:.0f} s", flush=True)

    # fine-model synthetic: sum_p G_ss,p * rate_ss,p + G_ds,p * rate_ds,p (FFT, no dt factor, as the inversion)
    n_pad = 1
    while n_pad < 2 * n_t:
        n_pad *= 2
    Rf = np.fft.rfft(rate, n_pad, axis=-1)           # (N, 2, nf)
    syn_fine = np.zeros(n_sta * n_comp * n_t)
    Gc = G.reshape(n_sta * n_comp, n_t, 2 * N)
    for p in range(N):
        for mech in range(2):
            col = Gc[:, :, 2 * p + mech]
            if not np.any(col):
                continue
            Y = np.fft.rfft(col, n_pad, axis=-1) * Rf[p, mech][None, :]
            syn_fine += np.fft.irfft(Y, n_pad, axis=-1)[:, :n_t].ravel()
    print(f"fine synthetic in {time.time() - t0:.0f} s", flush=True)

    # coarse reference synthetic (inversion STF)
    fm = np.loadtxt(a.model)
    dist = np.loadtxt(sa.SUBFAULT_DISTANCES_FILE, skiprows=2).reshape(-1)
    x = np.zeros(5 * N)
    x[0:4 * N:4], x[1:4 * N:4], x[2:4 * N:4], x[3:4 * N:4] = fm[:, 3] / 100.0, fm[:, 4], fm[:, 8], fm[:, 9]
    v = np.where(fm[:, 7] > 1e-3, dist / np.maximum(fm[:, 7], 1e-3), 3000.0); v[dist <= 0] = 3000.0
    x[4 * N:] = v
    syn_coarse = np.sum(sa.compute_per_subfault_contribs(x, G, subfault_distances=dist), axis=0)

    trace_rms = np.zeros(n_sta * n_comp)
    for i in range(n_sta):
        rms = [max(float(np.sqrt(np.mean(d[(i * n_comp + j) * n_t:(i * n_comp + j + 1) * n_t] ** 2))), 1e-10) for j in range(n_comp)]
        trace_rms[i * n_comp:(i + 1) * n_comp] = max(rms)
    mis = lambda s: (lambda m: m[0] if isinstance(m, tuple) else m)(sa.compute_waveform_misfit(d, s, trace_rms))
    out = {"tag": a.tag, "band_hz": [sa.HIGHPASS_CUTOFF_HZ, sa.LOWPASS_CUTOFF_HZ], "n_stations": n_sta,
           "misfit_zero": float(mis(np.zeros_like(d))), "misfit_coarse": float(mis(syn_coarse)), "misfit_fine": float(mis(syn_fine)),
           "vr_coarse": float(1 - np.sum((d - syn_coarse) ** 2) / np.sum(d ** 2)), "vr_fine": float(1 - np.sum((d - syn_fine) ** 2) / np.sum(d ** 2)),
           "fine_vs_coarse_rel_l2": float(np.linalg.norm(syn_fine - syn_coarse) / np.linalg.norm(syn_coarse)),
           "fine_vs_coarse_cc": float(np.dot(syn_fine, syn_coarse) / np.linalg.norm(syn_fine) / np.linalg.norm(syn_coarse)),
           "fine_over_coarse_rms": float(np.sqrt(np.mean(syn_fine ** 2) / np.mean(syn_coarse ** 2)))}
    print(json.dumps(out, indent=1))
    np.savez(os.path.join(os.path.dirname(a.rupture), f"lf_check_{a.tag}.npz"), syn_fine=syn_fine.reshape(n_sta, n_comp, n_t).astype(np.float32),
             syn_coarse=syn_coarse.reshape(n_sta, n_comp, n_t).astype(np.float32), obs=d.reshape(n_sta, n_comp, n_t).astype(np.float32),
             stations=stations, dt=dt, rate=rate.astype(np.float32))
    json.dump(out, open(os.path.join(os.path.dirname(a.rupture), f"lf_check_{a.tag}.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Df, Sf, Sc = (arr.reshape(n_sta, n_comp, n_t) for arr in (d, syn_fine, syn_coarse))
    pick = [stations.index(s) for s in ("F015", "F049", "F025", "E053", "F045", "B045") if s in stations][:6]
    t = np.arange(n_t) * dt
    fig, axes = plt.subplots(len(pick), 3, figsize=(16, 2.2 * len(pick)), sharex=True)
    for r, i in enumerate(pick):
        for c in range(3):
            ax = axes[r, c]
            ax.plot(t, Df[i, c], "k", lw=0.8, label="data")
            ax.plot(t, Sc[i, c], "C0", lw=0.8, label="coarse (inversion STF)")
            ax.plot(t, Sf[i, c], "C3", lw=0.8, label=f"fine {a.tag}")
            ax.set_xlim(0, 100); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(stations[i])
            if r == 0:
                ax.set_title("ENZ"[c])
    axes[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle(f"0.05-0.25 Hz: fine rupture vs coarse model vs data; fine/coarse rel L2 {out['fine_vs_coarse_rel_l2']:.2f}, "
                 f"misfit coarse {out['misfit_coarse']:.1f} fine {out['misfit_fine']:.1f} (zero {out['misfit_zero']:.1f})", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(os.path.dirname(a.rupture), f"lf_check_{a.tag}.png"), dpi=110)
    print(f"wrote lf_check_{a.tag}.json/.npz/.png in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
