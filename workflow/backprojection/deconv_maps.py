#!/usr/bin/env python
"""Deconvolve the synthetic point response P (18:26 Hercules point source stacked at its true location) from the linear
envelope stack at every plane grid point: S(p, t0) = sum_tau q(p, tau) P(t0 - tau), q >= 0 (NNLS + 2nd-difference damping).
Output: q cubes (bp_deconv_<tag>.npz) and a comparison figure of time-window maps for several tags."""
import sys, numpy as np
from scipy.optimize import nnls
d = np.load("hf_stf_deconv.npz"); t0p = d["t0"]; P = d["P_syn"] / d["P_syn"].max()
taus = np.arange(-5, 60.01, 1.0)
def deconv_cube(stack, t0s):
    A = np.zeros((len(t0s), len(taus)))
    for j, tau in enumerate(taus): A[:, j] = np.interp(t0s - tau, t0p, P, left=0, right=0)
    D2 = np.diff(np.eye(len(taus)), 2, axis=0); lam = 0.3 * np.abs(A).max(); Aaug = np.vstack([A, lam * D2])
    ny, nx, nt = stack.shape; q = np.zeros((ny, nx, len(taus)))
    for iy in range(ny):
        for ix in range(nx):
            S = stack[iy, ix]; q[iy, ix] = nnls(Aaug, np.r_[S, np.zeros(D2.shape[0])], maxiter=3000)[0]
    return q
tags = sys.argv[1:]
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
wins = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 45)]
fig, axs = plt.subplots(len(tags), len(wins) + 1, figsize=(3.2 * (len(wins) + 1), 3.3 * len(tags)))
for r, tag in enumerate(tags):
    b = np.load(f"bp_{tag}.npz", allow_pickle=True); q = deconv_cube(b["stack"], b["t0"])
    np.savez(f"bp_deconv_{tag}.npz", q=q, taus=taus, s_km=b["s_km"], w_km=b["w_km"])
    vmax = q.max(); hist = q.sum(axis=(0, 1)); cum = np.cumsum(hist) / hist.sum()
    for c, (ta, tb) in enumerate(wins):
        m = (taus >= ta) & (taus < tb); img = q[:, :, m].sum(axis=2) / m.sum()
        ax = axs[r, c]; ax.imshow(img, extent=[0, 105, 105, 0], cmap="magma_r", vmin=0, vmax=vmax, aspect="equal")
        ax.plot(31.5, 38.5, "*", color="lime", ms=10, mec="k"); ax.set_title(f"{tag}: {ta}-{tb} s", fontsize=8)
        if c == 0: ax.set_ylabel("down dip [km]")
        ax.set_xlabel("along strike [km]")
    ax = axs[r, -1]; ax.plot(taus, hist / hist.max(), "k"); ax.fill_between(taus, 0, hist / hist.max(), color="0.8")
    ax.set_title(f"sum over the plane: 5-95 % {taus[np.searchsorted(cum, .05)]:.0f}..{taus[np.searchsorted(cum, .95)]:.0f} s, peak {taus[hist.argmax()]:.0f} s", fontsize=8); ax.set_xlabel("source time [s]"); ax.grid(alpha=.3)
    iy, ix = np.unravel_index(q.sum(axis=2).argmax(), q.shape[:2])
    print(f"{tag}: plane-summed q 5-95 % {taus[np.searchsorted(cum, .05)]:.0f}..{taus[np.searchsorted(cum, .95)]:.0f} s, peak {taus[hist.argmax()]:.0f} s; "
          f"time-integrated maximum at s = {b['s_km'][ix]:.0f} km, w = {b['w_km'][iy]:.0f} km; share of q within 0-20 s: {q[:, :, (taus >= 0) & (taus < 20)].sum() / q.sum():.2f}")
fig.suptitle("deconvolved 1-2 Hz envelope back-projection (q = HF radiation per unit time), maps averaged over source-time windows", fontsize=10)
fig.tight_layout(); fig.savefig("bp_deconv_maps.png", dpi=100); print("wrote bp_deconv_maps.png")
