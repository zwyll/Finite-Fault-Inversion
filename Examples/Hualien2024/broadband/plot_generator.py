#!/usr/bin/env python
"""
Illustrate the rupture generator (README "step 4") on one rupture directory:
  generator_fields_<tag>.png : coarse 7 km inverted fields -> fine 1 km fields (slip, rake, rupture time, rise time) + slip spectrum
  generator_stf_<tag>.png    : inversion sinusoid vs Liu pulse (centroid matching, spectra); sub-sources of one patch summed into
                               the effective patch slip-rate vs the inversion's (smeared) patch function
  generator_lfcheck_<tag>.png: 0.05-0.25 Hz data vs coarse synthetic vs fine synthetic (from check_lf_consistency.py) + per-station stats
Usage: python plot_generator.py --rupture rupture_r16d_rs07_dx1 --run ../runs_v2/run16_smear/d_smear7 --tag r16_rs07
"""
import argparse, csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_rupture import liu_stf, sinusoidal_centroid
HYP = (23.819, 121.562)


def sinus(T1, T2, dt):
    t = np.arange(0.0, T1 + T2, dt)
    s = np.where(t < T1, 1.0 - np.cos(np.pi * t / T1), 1.0 + np.cos(np.pi * (T1 - t) / T2))
    return t, s / np.trapezoid(s, dx=dt)


def place(out, t0, pulse, dt):
    k0 = int(round(t0 / dt)); n = min(len(pulse), len(out) - k0)
    if n > 0:
        out[k0:k0 + n] += pulse[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rupture", required=True); ap.add_argument("--run", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--smear-km", type=float, default=7.0)
    ap.add_argument("--stations-csv", default=os.path.join(HERE, "..", "..", "hercules_gf", "build_v2", "stations.csv"))
    a = ap.parse_args()
    R = np.load(os.path.join(a.rupture, "rupture.npz"), allow_pickle=True)
    slip, rake, trup, rise, kept = R["slip"], R["rake"], R["trup"], R["rise"], R["kept"]
    sc, rc, tc, risec = R["slip_coarse"], R["rake_coarse"], R["trup_coarse"], R["rise_coarse"]
    n_sub, dx = int(R["n_sub"]), float(R["dx_km"]); ny, nx = sc.shape; P = n_sub * dx
    fm = np.loadtxt(os.path.join(a.run, "fault_model.txt"), skiprows=14)
    ix, iy = fm[:, 4].astype(int) - 1, fm[:, 5].astype(int) - 1
    dist = np.loadtxt(os.path.join(a.run, "subfault_distances.txt"), skiprows=2).reshape(-1)
    vrup_c = np.full((ny, nx), np.nan)
    for p in range(len(dist)):
        if tc[iy[p], ix[p]] > 1e-3:
            vrup_c[iy[p], ix[p]] = dist[p] / tc[iy[p], ix[p]] / 1000.0
    mu = R["mu"]; M0 = float(R["M0"])
    xe_c, ye_c = np.arange(nx + 1) * P, np.arange(ny + 1) * P
    xe_f, ye_f = np.arange(slip.shape[1] + 1) * dx, np.arange(slip.shape[0] + 1) * dx
    Xc, Yc = np.meshgrid((np.arange(nx) + 0.5) * P, (np.arange(ny) + 0.5) * P)
    Xf, Yf = np.meshgrid((np.arange(slip.shape[1]) + 0.5) * dx, (np.arange(slip.shape[0]) + 0.5) * dx)
    hyp_xy = (4.5 * P, 5.5 * P)
    slip_f = np.where(kept, slip, np.nan)

    # ---------------- figure 1: fields ----------------
    fig, axes = plt.subplots(2, 4, figsize=(22, 10.5))
    vmax = max(np.nanmax(sc), np.nanmax(slip_f))
    def fault_ax(ax, ttl):
        ax.plot(*hyp_xy, "*", color="lime", ms=12, mec="k"); ax.invert_yaxis(); ax.set_aspect("equal")
        ax.set_title(ttl, fontsize=9); ax.set_xlabel("along strike SW -> NE [km]"); ax.set_ylabel("down dip [km]")
    im = axes[0, 0].pcolormesh(xe_c, ye_c, sc, cmap="hot_r", vmin=0, vmax=vmax)
    cs = axes[0, 0].contour(Xc, Yc, tc, levels=np.arange(0, 60, 5), colors="c", linewidths=0.8); axes[0, 0].clabel(cs, fmt="%d", fontsize=6)
    s_ = 2.5 / vmax
    axes[0, 0].quiver(Xc, Yc, s_ * sc * np.cos(np.radians(rc)), s_ * sc * np.sin(np.radians(rc)), angles="xy", scale_units="xy", scale=1, width=0.003)
    fig.colorbar(im, ax=axes[0, 0], shrink=0.8, label="slip [m]")
    fault_ax(axes[0, 0], f"inverted model: {nx}x{ny} patches of {P:.0f} km\nslip + rake (arrows) + rupture time [s]")
    im = axes[0, 1].pcolormesh(xe_f, ye_f, slip_f, cmap="hot_r", vmin=0, vmax=vmax)
    cs = axes[0, 1].contour(Xf, Yf, trup, levels=np.arange(0, 60, 5), colors="c", linewidths=0.6); axes[0, 1].clabel(cs, fmt="%d", fontsize=6)
    fig.colorbar(im, ax=axes[0, 1], shrink=0.8, label="slip [m]")
    fault_ax(axes[0, 1], f"generated rupture: {dx:.0f} km sub-sources ({int(kept.sum())} with slip > 1 cm)\n"
                         f"bilinear interpolation + k^-2 roughness, patch means preserved; M0 {M0:.2e} N m")
    # slip spectrum (radially averaged 2-D power spectrum of the fine slip vs the interpolated coarse slip)
    from scipy.ndimage import zoom
    coarse_up = zoom(sc, n_sub, order=1)
    def radial_ps(f2d):
        F = np.abs(np.fft.fftshift(np.fft.fft2(f2d - f2d.mean()))) ** 2
        ky = np.fft.fftshift(np.fft.fftfreq(f2d.shape[0], dx)); kx = np.fft.fftshift(np.fft.fftfreq(f2d.shape[1], dx))
        K = np.hypot(*np.meshgrid(kx, ky)); kb = np.logspace(np.log10(1 / (nx * P)), np.log10(0.5 / dx), 18)
        ps = [F[(K >= kb[i]) & (K < kb[i + 1])].mean() if np.any((K >= kb[i]) & (K < kb[i + 1])) else np.nan for i in range(len(kb) - 1)]
        return np.sqrt(kb[:-1] * kb[1:]), np.array(ps)
    k1, p1 = radial_ps(np.nan_to_num(slip)); k2, p2 = radial_ps(coarse_up)
    ax = axes[0, 2]
    ax.loglog(k2, p2, "C0o-", ms=4, label="interpolated inverted slip"); ax.loglog(k1, p1, "C3s-", ms=4, label="generated fine slip")
    kc = 1 / (2 * P); j = np.nanargmin(abs(k1 - kc)); ax.loglog(k1, p1[j] * (k1 / k1[j]) ** -4, "k--", lw=0.8, label="k^-4 power (k^-2 amplitude)")
    ax.axvline(1 / (2 * P), color="gray", lw=0.8); ax.text(1 / (2 * P) * 1.05, np.nanmax(p1) * 0.5, f"crossover 1/{2 * P:.0f} km", fontsize=7)
    ax.axvline(1 / P, color="gray", lw=0.8, ls=":"); ax.text(1 / P * 1.05, np.nanmax(p1) * 0.05, f"patch 1/{P:.0f} km", fontsize=7)
    ax.set_xlabel("wavenumber [1/km]"); ax.set_ylabel("slip power (radial average)"); ax.legend(fontsize=7); ax.set_title("slip spectrum: the inverted model stops at the patch\nscale, the generator continues it as k^-2", fontsize=9)
    im = axes[0, 3].pcolormesh(xe_f, ye_f, np.where(kept, rake, np.nan), cmap="twilight", vmin=30, vmax=130)
    fig.colorbar(im, ax=axes[0, 3], shrink=0.8, label="rake [deg]")
    fault_ax(axes[0, 3], "fine rake: inverted patch rake kept where slip > 0.1 m,\nsmoothed + 10 deg jitter elsewhere")
    im = axes[1, 0].pcolormesh(xe_c, ye_c, tc, cmap="viridis", vmin=0, vmax=np.nanmax(tc)); fig.colorbar(im, ax=axes[1, 0], shrink=0.8, label="rupture time [s]")
    fault_ax(axes[1, 0], f"inverted rupture time (one value per patch; v_rup median {np.nanmedian(vrup_c):.1f} km/s)")
    im = axes[1, 1].pcolormesh(xe_f, ye_f, np.where(kept, trup, np.nan), cmap="viridis", vmin=0, vmax=np.nanmax(tc)); fig.colorbar(im, ax=axes[1, 1], shrink=0.8, label="rupture time [s]")
    fault_ax(axes[1, 1], "fine rupture time: interpolated field + slip-correlated advance\n+ k^-2 perturbation (0.4 s), patch means restored")
    vr = max(np.nanmax(risec), np.nanmax(rise))
    im = axes[1, 2].pcolormesh(xe_c, ye_c, risec, cmap="magma_r", vmin=0, vmax=vr); fig.colorbar(im, ax=axes[1, 2], shrink=0.8, label="rise time T1+T2 [s]")
    fault_ax(axes[1, 2], "inverted rise time (slip-scaled rule 2.0 sqrt(slip), 0.5-4 s)")
    im = axes[1, 3].pcolormesh(xe_f, ye_f, np.where(kept, rise, np.nan), cmap="magma_r", vmin=0, vmax=vr); fig.colorbar(im, ax=axes[1, 3], shrink=0.8, label="rise time [s]")
    w = kept & (slip > 0.5)
    fault_ax(axes[1, 3], f"fine rise time = interpolated T1+T2 x rise scale (median {np.median(rise[w]):.2f} s where slip > 0.5 m)")
    fig.suptitle(f"{a.tag}: rupture generator, coarse inverted model (left of each pair) -> fine rupture for Hercules (right)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=3.0); fig.savefig(os.path.join(HERE, f"generator_fields_{a.tag}.png"), dpi=110); plt.close(fig)

    # ---------------- figure 2: slip-rate functions ----------------
    dt = 0.005
    j0, i0 = np.unravel_index(np.nanargmax(sc), sc.shape)       # peak-slip patch
    tau = float(np.median(rise[j0 * n_sub:(j0 + 1) * n_sub, i0 * n_sub:(i0 + 1) * n_sub]))
    T1 = T2 = 0.5 * float(risec[j0, i0])
    tS, sS = sinus(T1, T2, dt); tL, sL = liu_stf(T1 + T2, dt); tL2, sL2 = liu_stf(tau, dt)
    cS = sinusoidal_centroid(T1, T2); cL = float(np.sum(tL * sL) / np.sum(sL))
    fig = plt.figure(figsize=(18, 9)); gs = GridSpec(2, 3, figure=fig)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(tS, sS, "C0", lw=2, label=f"inversion: sinusoid T1 = T2 = {T1:.2f} s")
    ax.plot(tL, sL, "C3", lw=2, label=f"generator: Liu pulse, same duration {T1 + T2:.2f} s")
    ax.plot(tL2, sL2, "C3--", lw=1.2, label=f"Liu pulse, rise x 0.7 = {tau:.2f} s (used)")
    ax.axvline(cS, color="C0", ls=":", lw=1); ax.axvline(cL, color="C3", ls=":", lw=1)
    ax.annotate("", xy=(cS, 0.92 * sL.max()), xytext=(cL, 0.92 * sL.max()), arrowprops=dict(arrowstyle="->", color="k"))
    ax.text(0.5 * (cS + cL), 0.95 * sL.max(), f"centroid shift {cS - cL:.2f} s\n(generator delays the Liu onset by this)", ha="center", fontsize=8)
    ax.set_xlabel("time after patch onset [s]"); ax.set_ylabel("slip rate / slip [1/s]"); ax.legend(fontsize=7, loc="upper right"); ax.set_xlim(0, 2.5)
    ax.set_title("(a) slip-rate functions, unit slip, peak-slip patch", fontsize=9)
    ax = fig.add_subplot(gs[0, 1])
    def spec(s):
        n = 2 ** 15; f = np.fft.rfftfreq(n, dt); return f, np.abs(np.fft.rfft(s, n)) * dt
    for s_, c, lab in ((sS, "C0", "sinusoid"), (sL, "C3", "Liu, same duration"), (sL2, "C3--", f"Liu, {tau:.2f} s")):
        f, S = spec(s_); ax.plot(f, S, c, lw=1.5, label=lab)
    ax.axvspan(0.05, 0.25, color="gold", alpha=0.3); ax.text(0.09, 0.08, "inversion band", fontsize=8)
    ax.axvspan(0.25, 1.0, color="gray", alpha=0.12); ax.text(0.45, 0.08, "generator only", fontsize=8)
    ax.set_xscale("log"); ax.set_xlim(0.02, 2); ax.set_ylim(0, 1.05); ax.set_xlabel("frequency [Hz]"); ax.set_ylabel("|moment-rate spectrum| / M0")
    ax.legend(fontsize=7); ax.set_title("(b) spectra: identical below 0.25 Hz once centroids match;\nthe Liu pulse keeps the 0.5-1 Hz energy the sinusoid lacks", fontsize=9)
    # (c) sub-sources of the peak patch
    n_t = int(40 / dt); t = np.arange(n_t) * dt
    eff = np.zeros(n_t); Dp = 0.0
    sub = []
    for jj in range(j0 * n_sub, (j0 + 1) * n_sub):
        for ii in range(i0 * n_sub, (i0 + 1) * n_sub):
            if not kept[jj, ii]:
                continue
            D = slip[jj, ii]; Dp += D / n_sub ** 2
            tl, pl = liu_stf(rise[jj, ii], dt); pulse = np.zeros(n_t); place(pulse, trup[jj, ii], pl * D / n_sub ** 2, dt)
            eff += pulse; sub.append(pulse)
    coarse = np.zeros(n_t); place(coarse, tc[j0, i0], sS * sc[j0, i0], dt)
    Tb = a.smear_km / max(vrup_c[j0, i0], 1e-3); nb = max(int(round(Tb / dt)), 1)
    box = np.ones(nb) / nb
    smeared = np.convolve(coarse, box, mode="full")[:n_t]
    smeared = np.roll(smeared, -nb // 2)                       # centroid-preserving (zero-phase) boxcar
    ax = fig.add_subplot(gs[1, 0:2])
    for k, pulse in enumerate(sub):
        ax.plot(t, pulse, color="gray", lw=0.4, alpha=0.6, label="49 sub-source Liu pulses (slip-weighted)" if k == 0 else None)
    ax.plot(t, eff, "C3", lw=2, label="sum = effective patch slip-rate of the fine rupture")
    ax.plot(t, coarse, "C0", lw=1.5, label=f"inversion patch function: sinusoid at t_rup = {tc[j0, i0]:.1f} s (point patch)")
    ax.plot(t, smeared, "C2", lw=1.8, ls="--", label=f"inversion with PATCH_SMEAR_KM: sinusoid * boxcar({a.smear_km:.0f} km / {vrup_c[j0, i0]:.1f} km/s = {Tb:.1f} s)")
    ax.set_xlim(tc[j0, i0] - 4, tc[j0, i0] + 8); ax.set_xlabel("time after origin [s]"); ax.set_ylabel("patch slip rate [m/s]"); ax.legend(fontsize=7)
    ax.set_title(f"(c) peak-slip patch (ix {i0 + 1}, iy {j0 + 1}, {sc[j0, i0]:.2f} m): the fine rupture crosses the 7 km patch in ~{Tb:.1f} s, "
                 f"which the point-patch kernel cannot represent; the run 16 smear restores it", fontsize=9)
    ax = fig.add_subplot(gs[1, 2])
    for s_, c, lab in ((coarse, "C0", "point patch (runs 01-15)"), (smeared, "C2--", "smeared patch (run 16)"), (eff, "C3", "fine rupture sum")):
        f, S = spec(s_); ax.plot(f, S / S[0], c, lw=1.5, label=lab)
    ax.axvspan(0.05, 0.25, color="gold", alpha=0.3); ax.set_xscale("log"); ax.set_xlim(0.02, 2); ax.set_ylim(0, 1.05)
    ax.set_xlabel("frequency [Hz]"); ax.set_ylabel("|spectrum| / M0,patch"); ax.legend(fontsize=7)
    ax.set_title("(d) spectra of (c): the smeared inversion function matches the\nfine-rupture sum in the inversion band", fontsize=9)
    fig.suptitle(f"{a.tag}: slip-rate functions and the within-patch propagation", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(os.path.join(HERE, f"generator_stf_{a.tag}.png"), dpi=110); plt.close(fig)

    # ---------------- figure 3: low-frequency consistency ----------------
    lf_tag = os.path.basename(os.path.normpath(a.rupture)).replace("rupture_", "").replace("_dx1", "")
    L = np.load(os.path.join(a.rupture, f"lf_check_{lf_tag}.npz"), allow_pickle=True)
    stations = [str(s) for s in L["stations"]]; dtl = float(L["dt"]); tl = np.arange(L["obs"].shape[-1]) * dtl; it = tl <= 100
    st = {r["name"]: r for r in csv.DictReader(open(a.stations_csv))}
    dist_sta = np.array([np.hypot((float(st[s]["lat"]) - HYP[0]) * 111.2, (float(st[s]["lon"]) - HYP[1]) * 111.2 * np.cos(np.radians(HYP[0]))) for s in stations])
    order = np.argsort(dist_sta); sel = order[np.linspace(0, len(order) - 1, 6).round().astype(int)]
    fig = plt.figure(figsize=(18, 11)); gs = GridSpec(7, 3, figure=fig, height_ratios=[1] * 6 + [1.6])
    for r, i in enumerate(sel):
        nrm = np.abs(L["obs"][i][:, it]).max()
        for c in range(3):
            ax = fig.add_subplot(gs[r, c])
            ax.plot(tl[it], L["obs"][i, c, it] / nrm, "k", lw=0.8, label="data")
            ax.plot(tl[it], L["syn_coarse"][i, c, it] / nrm, "C0", lw=0.8, label="inverted 7 km model through the kernels")
            ax.plot(tl[it], L["syn_fine"][i, c, it] / nrm, "C3", lw=0.8, label="fine 1 km rupture through the same kernels")
            ax.set_yticks([]); ax.set_ylim(-1.1, 1.1); ax.set_xlim(0, 100)
            if c == 0:
                ax.set_ylabel(f"{stations[i]}\n{dist_sta[i]:.0f} km", fontsize=8)
            if r == 0:
                ax.set_title("ENZ"[c] + "  (0.05-0.25 Hz)", fontsize=9)
                if c == 0:
                    ax.legend(fontsize=6, loc="upper left")
            if r < 5:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("time [s]", fontsize=8)
    cc = np.array([np.sum(L["syn_fine"][i] * L["syn_coarse"][i]) / np.sqrt(np.sum(L["syn_fine"][i] ** 2) * np.sum(L["syn_coarse"][i] ** 2)) for i in range(len(stations))])
    ar = np.array([np.sqrt(np.mean(L["syn_fine"][i] ** 2) / np.mean(L["syn_coarse"][i] ** 2)) for i in range(len(stations))])
    ax = fig.add_subplot(gs[6, 0]); ax.scatter(dist_sta, cc, s=18, c="C3"); ax.axhline(np.median(cc), color="k", lw=0.8, ls="--")
    ax.set_ylim(0.6, 1.0); ax.set_xlabel("hypocentral distance [km]"); ax.set_ylabel("cc fine vs coarse"); ax.set_title(f"per-station correlation fine vs coarse synthetic, median {np.median(cc):.3f}", fontsize=9)
    ax = fig.add_subplot(gs[6, 1]); ax.scatter(dist_sta, ar, s=18, c="C3"); ax.axhline(1, color="k", lw=0.8); ax.axhline(np.exp(np.median(np.log(ar))), color="k", lw=0.8, ls="--")
    ax.set_yscale("log"); ax.set_ylim(0.5, 2); ax.set_xlabel("hypocentral distance [km]"); ax.set_ylabel("RMS fine / coarse"); ax.set_title(f"per-station amplitude fine / coarse, median {np.exp(np.median(np.log(ar))):.3f}", fontsize=9)
    ax = fig.add_subplot(gs[6, 2]); ax.axis("off")
    import json
    J = json.load(open(os.path.join(a.rupture, f"lf_check_{lf_tag}.json")))
    ax.text(0, 0.95, "check_lf_consistency.py: the fine rupture's sub-sources are summed per 7 km patch\n"
                     "into effective strike-slip / dip-slip slip-rate functions and convolved with the\n"
                     "same kernels as the inversion -> the fine model's 0.05-0.25 Hz prediction with no\n"
                     "new simulation. Rules that keep it consistent: match every patch's moment centroid,\n"
                     "keep the inverted rake where slip > 0.1 m, preserve patch mean slip and onset.\n\n"
                     f"misfit: coarse {J['misfit_coarse']:.1f}, fine {J['misfit_fine']:.1f} (zero slip {J['misfit_zero']:.0f})\n"
                     f"VR: coarse {J['vr_coarse']:.3f}, fine {J['vr_fine']:.3f}\n"
                     f"fine vs coarse: cc {J['fine_vs_coarse_cc']:.3f}, RMS ratio {J['fine_over_coarse_rms']:.3f}, rel. L2 {J['fine_vs_coarse_rel_l2']:.2f}",
            va="top", fontsize=8.5, family="monospace", transform=ax.transAxes)
    fig.suptitle(f"{a.tag}: low-frequency consistency of the generated rupture with the inverted model (74 stations, 0.05-0.25 Hz)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(os.path.join(HERE, f"generator_lfcheck_{a.tag}.png"), dpi=110); plt.close(fig)
    print("wrote", [f"generator_{k}_{a.tag}.png" for k in ("fields", "stf", "lfcheck")])


if __name__ == "__main__":
    main()
