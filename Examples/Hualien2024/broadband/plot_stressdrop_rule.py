#!/usr/bin/env python
"""Explainer figures for the stress-drop-weighted rise-time rule (gen_rupture.py --rise-stressdrop).
  python plot_stressdrop_rule.py   -> stressdrop_rule_1_stress.png, stressdrop_rule_2_effect.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from gen_rupture import static_stress_drop

base = np.load("rupture_r16d_rs05_dx05/rupture.npz", allow_pickle=True)
sd = np.load("rupture_r16d_sd_dx05/rupture.npz", allow_pickle=True)
P = 7.0; nx = ny = 15
slip_c = sd["slip_coarse"]; dxf = float(sd["dx_km"]); s_f, w_f = sd["s_km"], sd["w_km"]
Sf, Wf = np.meshgrid(s_f, w_f)
s_c = (np.arange(nx) + 0.5) * P; w_c = (np.arange(ny) + 0.5) * P
f = RegularGridInterpolator((w_c, s_c), slip_c, method="linear", bounds_error=False, fill_value=None)
slip_lf = np.clip(f(np.column_stack([Wf.ravel(), Sf.ravel()])).reshape(Wf.shape), 0, None)
mu_f = sd["mu"]; mu_mean = float(np.sum(mu_f * slip_lf) / np.sum(slip_lf))
rake = 84.0; n_pt = int(round(P / dxf))
ds_zero = static_stress_drop(slip_lf, dxf * 1e3, mu_mean, rake) / 1e6                       # zero-padded, raw
ds_zero_s = gaussian_filter(ds_zero, 1.0 * P / dxf, mode="nearest")
ds_ext = static_stress_drop(slip_lf, dxf * 1e3, mu_mean, rake, ext_cells=n_pt, taper_cells=2 * n_pt) / 1e6
ds_ext_s = gaussian_filter(ds_ext, 1.0 * P / dxf, mode="nearest")
ext = [0, nx * P, ny * P, 0]
hx, hy = 5, 6

# ---------- figure 1: from slip to stress drop
fig, axs = plt.subplots(2, 3, figsize=(16, 9.5))
def show(ax, v, ttl, cmap, sym=False, vmax=None):
    kw = {}
    if sym:
        m = vmax or np.abs(v).max(); kw = dict(vmin=-m, vmax=m)
    im = ax.imshow(v, extent=ext, cmap=cmap, aspect="equal", interpolation="nearest", **kw)
    ax.plot((hx - 0.5) * P, (hy - 0.5) * P, "*", color="lime", ms=12, mec="k")
    ax.set_title(ttl, fontsize=10); fig.colorbar(im, ax=ax, shrink=0.75)
    ax.set_xlabel("along strike [km] (SW -> NE)"); ax.set_ylabel("down dip [km]")
show(axs[0, 0], slip_c, "(a) inverted slip, 7 km patches [m]\n(what the 0.05-0.25 Hz data constrain)", "hot_r")
show(axs[0, 1], slip_lf, "(b) bilinear interpolation on the 0.5 km grid [m]\n= input of the stress computation (no k^-2 roughness)", "hot_r")
show(axs[0, 2], ds_zero, "(c) static stress drop, plane zero-padded, no smoothing [MPa]\nAndrews (1980) kernel: spikes at patch edges and at the plane boundary", "RdBu_r", sym=True, vmax=20)
show(axs[1, 0], ds_zero_s, "(d) zero-padded, smoothed to the patch scale [MPa]\nthe plane boundary (slip 0.4-0.9 m cut to 0) dominates -> HF to the fault ends", "RdBu_r", sym=True, vmax=6)
show(axs[1, 1], ds_ext_s, "(e) FINAL: slip continued past the plane edge + tapered,\nsmoothed to the patch scale [MPa] -> asperity dominates", "RdBu_r", sym=True, vmax=3)
# profile along strike through the asperity row and the top row
ax = axs[1, 2]
j_top = n_pt // 2                       # centre of the top patch row
j_asp = int(4.5 * n_pt)                 # row 5 (1-based), through the asperity
for j, lab, ls in ((j_asp, "row through the asperity (w = 31 km)", "-"), (j_top, "top row (w = 3.5 km)", "--")):
    ax.plot(s_f, ds_zero_s[j], "C3", ls=ls, label=f"zero-padded, {lab}")
    ax.plot(s_f, ds_ext_s[j], "C0", ls=ls, label=f"edge-extended, {lab}")
ax2 = ax.twinx(); ax2.plot(s_f, slip_lf[j_asp], "k", lw=1, alpha=.5); ax2.plot(s_f, slip_lf[j_top], "k--", lw=1, alpha=.5); ax2.set_ylabel("slip [m] (grey)")
ax.axhline(0, color="k", lw=.5); ax.set_xlabel("along strike [km]"); ax.set_ylabel("stress drop [MPa]")
ax.set_title("(f) along-strike profiles (smoothed): the zero-padded version\nputs 2-6 MPa on the truncated NE/SW ends", fontsize=10); ax.legend(fontsize=7); ax.grid(alpha=.3)
fig.suptitle("Stress-drop rule, step 1: static stress drop of the inverted slip  (stress_drop(k) = mu/(2|k|) [k_par^2/(1-nu) + k_perp^2] D(k))", fontsize=11)
fig.tight_layout(); fig.savefig("stressdrop_rule_1_stress.png", dpi=110)

# ---------- figure 2: rule and effect
def hfw(r):
    k = r["kept"].astype(bool); m0 = r["mu"] * r["slip"] * (dxf * 1e3) ** 2
    return np.where(k, m0 / r["rise"] ** 2, 0.0), np.where(k, m0, 0.0)
w_b, m0_b = hfw(base); w_s, m0_s = hfw(sd)
fig, axs = plt.subplots(2, 3, figsize=(16, 9.5))
show(axs[0, 0], base["rise"], "(a) rise time, base rs05 [s]\n(0.5 x inverted T1+T2, floor 0.3 s: short everywhere, incl. low-slip ends)", "viridis")
show(axs[0, 1], sd["rise"], "(b) rise time, stress-drop rule [s]\ntau = C sqrt(mu D / max(stress drop, floor)): short in the asperity, long outside", "viridis")
ax = axs[0, 2]
k = sd["kept"].astype(bool)
sdm = sd["stress_drop_MPa"]; floor = 0.05 * 0.90
sc = ax.scatter(np.maximum(sdm[k], floor), sd["rise"][k], c=sd["slip"][k], s=2, cmap="hot_r", vmin=0, vmax=2)
xx = np.logspace(np.log10(floor), np.log10(3), 50)
for D in (0.3, 1.0, 2.0):
    ax.plot(xx, 2.827e-3 * np.sqrt(mu_mean * D / (xx * 1e6)), "k--", lw=.8); ax.text(3.1, 2.827e-3 * np.sqrt(mu_mean * D / 3e6), f"D={D} m", fontsize=7, va="center")
ax.axvline(floor, color="0.5", lw=.8); ax.text(floor * 1.05, 2.8, "floor = 5 % of mean", fontsize=7, color="0.4")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("local stress drop [MPa] (floored)"); ax.set_ylabel("rise time [s]")
ax.set_title("(c) the rule per sub-source: tau = C sqrt(mu D / stress drop)\nso HF level ~ M0/tau^2 = D mu dx^2 / tau^2 ~ stress drop", fontsize=10); fig.colorbar(sc, ax=ax, shrink=.75, label="slip [m]"); ax.grid(alpha=.3, which="both")
vmax = np.percentile(w_b, 99.5)
show(axs[1, 0], w_b / vmax, "(d) HF weight M0/tau^2 per sub-source, base (normalised)\n45 % of it from sub-sources rupturing after 20 s", "magma_r")
show(axs[1, 1], w_s / vmax, "(e) HF weight, stress-drop rule (same total, same colour scale)\n24 % after 20 s; asperity 25 % -> 72 %", "magma_r")
ax = axs[1, 2]
t = base["trup"]
for w, m0, r, lab, c in ((w_b, m0_b, base, "base rs05", "C3"), (w_s, m0_s, sd, "stress-drop rule", "C0")):
    tt = r["trup"]; o = np.argsort(tt.ravel()); cw = np.cumsum(w.ravel()[o]) / w.sum(); cm = np.cumsum(m0.ravel()[o]) / m0.sum()
    ax.plot(tt.ravel()[o], cw, c, label=f"HF weight, {lab}")
    if lab.startswith("base"):
        ax.plot(tt.ravel()[o], cm, "k:", label="moment (same for both)")
ax.axvline(20, color="0.5", lw=.8); ax.set_xlim(0, 40); ax.set_ylim(0, 1); ax.grid(alpha=.3)
ax.set_xlabel("rupture onset time of the sub-source [s]"); ax.set_ylabel("cumulative fraction")
ax.set_title("(f) when the HF is radiated: cumulative HF weight vs rupture time\n(moment unchanged; the data want the 1-2 Hz energy early and compact)", fontsize=10); ax.legend(fontsize=8)
fig.suptitle("Stress-drop rule, step 2: rise times from the stress drop, total HF weight held equal to the base case", fontsize=11)
fig.tight_layout(); fig.savefig("stressdrop_rule_2_effect.png", dpi=110)
print("wrote stressdrop_rule_1_stress.png stressdrop_rule_2_effect.png")
