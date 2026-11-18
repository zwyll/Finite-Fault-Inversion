#!/usr/bin/env python
"""Explain the radially averaged 2-D slip spectrum: field -> 2-D FFT (k_s, k_w) -> rings of constant |k| -> one curve.
Usage: python plot_radial_spectrum_explainer.py --rupture rupture_r16d_rs07_dx1"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--rupture", required=True); a = ap.parse_args()
R = np.load(os.path.join(a.rupture, "rupture.npz"), allow_pickle=True)
slip = np.where(R["kept"], R["slip"], 0.0); dx = float(R["dx_km"]); ny, nx = slip.shape
L = nx * dx
# 2-D FFT and the wavenumber grid
F = np.fft.fftshift(np.fft.fft2(slip - slip.mean()))
P2 = np.abs(F) ** 2
ks = np.fft.fftshift(np.fft.fftfreq(nx, dx)); kw = np.fft.fftshift(np.fft.fftfreq(ny, dx))
KS, KW = np.meshgrid(ks, kw); K = np.hypot(KS, KW)
kb = np.logspace(np.log10(1 / L), np.log10(0.5 / dx), 18); kmid = np.sqrt(kb[:-1] * kb[1:])
Pr = np.array([P2[(K >= kb[i]) & (K < kb[i + 1])].mean() for i in range(len(kb) - 1)])

fig, axes = plt.subplots(2, 3, figsize=(19, 11.5))
s = (np.arange(nx) + 0.5) * dx; w = (np.arange(ny) + 0.5) * dx
# (a) the field
ax = axes[0, 0]
im = ax.pcolormesh(np.arange(nx + 1) * dx, np.arange(ny + 1) * dx, slip, cmap="hot_r"); ax.invert_yaxis(); ax.set_aspect("equal")
fig.colorbar(im, ax=ax, shrink=0.8, label="slip [m]")
ax.set_xlabel("s = along strike [km]"); ax.set_ylabel("w = down dip [km]")
ax.set_title("(a) slip(s, w): a function of TWO coordinates,\n105 x 105 samples at 1 km", fontsize=10)
# (b) the 2-D spectrum
ax = axes[0, 1]
im = ax.pcolormesh(ks, kw, np.log10(P2 + 1e-3), cmap="viridis", shading="nearest"); ax.set_aspect("equal")
fig.colorbar(im, ax=ax, shrink=0.8, label="log10 power")
for r, c in ((1 / 14, "w"), (1 / 7, "w"), (0.3, "w")):
    ax.add_patch(Circle((0, 0), r, fill=False, color=c, lw=1.2, ls="--"))
    ax.text(r * 0.72, r * 0.72, f"|k| = {r:.3g}/km", color="w", fontsize=8)
k_ex = 1 / 7
for ang, col in ((0, "C1"), (90, "C2"), (40, "C3")):
    kx_, ky_ = k_ex * np.cos(np.radians(ang)), k_ex * np.sin(np.radians(ang))
    ax.annotate("", xy=(kx_, ky_), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=col, lw=2))
kx_, ky_ = k_ex * np.cos(np.radians(40)), k_ex * np.sin(np.radians(40))
ax.plot([kx_, kx_], [0, ky_], color="C3", lw=1, ls=":"); ax.plot([0, kx_], [0, 0], color="C3", lw=1, ls=":")
ax.text(kx_ + 0.01, ky_ / 2, "k_w", color="C3", fontsize=9); ax.text(kx_ / 2, -0.03, "k_s", color="C3", fontsize=9)
ax.set_xlim(-0.5, 0.5); ax.set_ylim(-0.5, 0.5)
ax.set_xlabel("k_s = cycles per km along strike"); ax.set_ylabel("k_w = cycles per km down dip")
ax.set_title("(b) |FFT2|^2: one cell per wavenumber VECTOR (k_s, k_w);\ndashed rings = constant radial wavenumber |k| = sqrt(k_s^2 + k_w^2)", fontsize=10)
# (c) three plane waves on the same ring
ax = axes[0, 2]
S, W = np.meshgrid(s, w)
waves = [(0, "C1", "k = (1/7, 0): varies along strike only"), (90, "C2", "k = (0, 1/7): varies down dip only"), (40, "C3", "k = (0.109, 0.092): diagonal")]
ax.axis("off")
for n, (ang, col, lab) in enumerate(waves):
    sub = ax.inset_axes([0.0, 0.68 - 0.34 * n, 0.55, 0.3])
    kx_, ky_ = k_ex * np.cos(np.radians(ang)), k_ex * np.sin(np.radians(ang))
    sub.pcolormesh(np.arange(nx + 1) * dx, np.arange(ny + 1) * dx, np.cos(2 * np.pi * (kx_ * S + ky_ * W)), cmap="RdBu_r", vmin=-1, vmax=1)
    sub.set_aspect("equal"); sub.invert_yaxis(); sub.set_xticks([]); sub.set_yticks([])
    for sp in sub.spines.values():
        sp.set_edgecolor(col); sp.set_linewidth(2.5)
    ax.text(0.58, 0.83 - 0.34 * n, lab + f"\nwavelength 1/|k| = 7 km in every case\n-> same ring, same bin of the radial average", color=col, fontsize=8.5, va="center", transform=ax.transAxes)
ax.set_title("(c) three plane waves with the same |k| = 1/7 km but different direction", fontsize=10)
# (d) all cells vs |k|
ax = axes[1, 0]
m = K > 0
ax.scatter(K[m], P2[m], s=2, c="0.6", alpha=0.5, label="every FFT cell: (|k|, power)")
for e in kb:
    ax.axvline(e, color="C0", lw=0.4, alpha=0.6)
ax.loglog(kmid, Pr, "C3s-", ms=5, label="mean power in each |k| bin (the red curve)")
ax.set_xlim(8e-3, 0.8); ax.set_ylim(1e-2, 1e8)
ax.set_xlabel("|k| [1/km]"); ax.set_ylabel("power"); ax.legend(fontsize=8, loc="lower left")
ax.set_title("(d) collapse: plot each of the 11 025 cells at its |k| (grey),\naverage inside 17 log-spaced |k| bins (blue lines) -> one point per bin", fontsize=10)
# (e) how many cells per ring, and the ring in the 2-D plane for one bin
ax = axes[1, 1]
ib = np.argmin(abs(kmid - 1 / 7)); ring = (K >= kb[ib]) & (K < kb[ib + 1])
ax.pcolormesh(ks, kw, np.where(ring, np.log10(P2 + 1e-3), np.nan), cmap="viridis", shading="nearest"); ax.set_aspect("equal")
ax.pcolormesh(ks, kw, np.where(ring, np.nan, 0.0), cmap="Greys", vmin=-1, vmax=1, shading="nearest", alpha=0.15)
ax.set_xlim(-0.5, 0.5); ax.set_ylim(-0.5, 0.5); ax.set_xlabel("k_s [1/km]"); ax.set_ylabel("k_w [1/km]")
ax.set_title(f"(e) the cells of ONE bin, {kb[ib]:.3f} <= |k| < {kb[ib + 1]:.3f} /km: {ring.sum()} cells\n"
             f"in all directions; their mean is one red point in (d) and in the slip-spectrum figure", fontsize=10)
# (f) counts per bin
ax = axes[1, 2]
cnt = [int(((K >= kb[i]) & (K < kb[i + 1])).sum()) for i in range(len(kb) - 1)]
ax.bar(range(len(cnt)), cnt, color="C0"); ax.set_yscale("log")
ax.set_xticks(range(len(cnt))); ax.set_xticklabels([f"{k:.3f}" for k in kmid], rotation=90, fontsize=7)
ax.set_xlabel("bin centre |k| [1/km]"); ax.set_ylabel("cells in bin")
ax.set_title("(f) rings at larger |k| contain more cells (circumference grows with |k|),\nso the high-wavenumber points are better averaged than the low ones", fontsize=10)
fig.suptitle("Why a 2-D slip map gives a wavenumber vector, and how the spectrum collapses to one curve (fine rupture r16_rs07)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.96)); out = os.path.join(HERE, "radial_spectrum_explainer.png"); fig.savefig(out, dpi=110); print("wrote", out)
