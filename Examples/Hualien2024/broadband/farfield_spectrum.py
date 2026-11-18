#!/usr/bin/env python
"""Far-field moment-rate spectrum of a generated rupture (rupture.npz) seen from a set of take-off directions:
   M(f) = sum_k m_k * STF_k(f) * exp(-2 pi i f (t_k - (d . r_k)/beta))
(no geometric spreading, homogeneous beta). Compares ruptures with different sub-source spacing to isolate the
discretisation effect: a continuous rupture is represented correctly only up to ~ v_rup / (2 dx)."""
import argparse, numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_rupture import liu_stf
ap = argparse.ArgumentParser()
ap.add_argument("ruptures", nargs="+", help="rupture dirs (with rupture.npz)")
ap.add_argument("--beta", type=float, default=3.3)
ap.add_argument("--fig", default="farfield_spectrum.png")
a = ap.parse_args()
dirs = [(np.radians(az), np.radians(to)) for az in (0, 90, 180, 270) for to in (60, 120)]  # azimuth, take-off from down
f = np.geomspace(0.05, 4.0, 120)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ref = None
for rd in a.ruptures:
    z = np.load(os.path.join(rd, "rupture.npz"))
    slip, trup, rise, mu, kept = z["slip"], z["trup"], z["rise"], z["mu"], z["kept"]
    dx = float(z["dx_km"]); s, w = z["s_km"], z["w_km"]; strike, dip = float(z["strike"]), float(z["dip"])
    m0 = (mu * slip * (dx * 1e3) ** 2)[kept]; t0 = trup[kept]; tau = rise[kept]
    # sub-source positions in a local ENU-like frame: along-strike unit vector, down-dip unit vector
    sv = np.array([np.sin(np.radians(strike)), np.cos(np.radians(strike)), 0.0])
    dv = np.array([np.cos(np.radians(strike)) * np.cos(np.radians(dip)), -np.sin(np.radians(strike)) * np.cos(np.radians(dip)), -np.sin(np.radians(dip))])
    S, W = (np.meshgrid(s, w) if s.ndim == 1 else (s, w)); S, W = S[kept], W[kept]
    r = S[:, None] * sv + W[:, None] * dv            # km
    # STF spectra: group by rounded tau to save time
    taus = np.round(tau, 2); uniq = np.unique(taus)
    stf_spec = {}
    for tu in uniq:
        t, sr = liu_stf(float(tu), 0.005)
        stf_spec[tu] = np.array([np.trapezoid(sr * np.exp(-2j * np.pi * ff * t), t) for ff in f])
    STF = np.array([stf_spec[tu] for tu in taus])   # (n, nf)
    spec = []
    for az, to in dirs:
        d = np.array([np.sin(to) * np.sin(az), np.sin(to) * np.cos(az), -np.cos(to)])  # unit vector towards receiver (E,N,Up)
        tt = t0 - (r @ d) / a.beta
        ph = np.exp(-2j * np.pi * f[None, :] * tt[:, None])
        spec.append(np.abs(np.sum(m0[:, None] * STF * ph, axis=0)))
    spec = np.array(spec); med = np.exp(np.mean(np.log(spec), axis=0))
    lab = f"{os.path.basename(rd)} (dx {dx:g} km, {m0.size} sources)"
    ax[0].loglog(f, med, label=lab)
    if ref is None:
        ref = med
    else:
        ax[1].semilogx(f, med / ref, label=f"{os.path.basename(rd)} / {os.path.basename(a.ruptures[0])}")
    print(lab, "M0 %.3e" % m0.sum(), " |M(f)| at 0.5/1/1.5/2/3 Hz:", " ".join(f"{np.interp(x, f, med):.3e}" for x in (0.5, 1, 1.5, 2, 3)))
ax[0].set_xlabel("f (Hz)"); ax[0].set_ylabel("|moment-rate spectrum| (N m), geometric mean over 8 directions"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ax[1].axhline(1, color="k", lw=.5); ax[1].set_xlabel("f (Hz)"); ax[1].set_ylabel("ratio"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
for x in (1.15, 2.3): ax[1].axvline(x, color="0.6", ls="--", lw=.8)
fig.suptitle("far-field S moment-rate spectra (beta 3.3 km/s, homogeneous): sub-source discretisation effect"); fig.tight_layout()
fig.savefig(a.fig, dpi=130); print("figure:", a.fig)
