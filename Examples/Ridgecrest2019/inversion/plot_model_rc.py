#!/usr/bin/env python
"""
Plot a multi-plane inverted model (sa_inversion_heatbath_GPU_MPI_v2 output: lat lon depth slip_cm rake strike dip t_rup t1 t2),
one row of panels per plane (from kernel_manifest.json planes[] in the current directory): slip with rake vectors and
rupture-time contours, rise time T1+T2; prints moment per plane, Mw, slip statistics, slip-weighted rake.
  ~/venvs/ffi/bin/python plot_model_rc.py m71_run01_model.txt [--out fig.png] [--title ...]
"""
import argparse, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_m = json.load(open(os.path.join(HERE, "kernel_manifest.json")))
PLANES = _m["planes"]


def load_model(path):
    m = np.loadtxt(path)
    return {"lat": m[:, 0], "lon": m[:, 1], "depth": m[:, 2], "slip": m[:, 3] / 100.0, "rake": m[:, 4], "strike": m[:, 5], "dip": m[:, 6],
            "t_rup": m[:, 7], "t1": m[:, 8], "t2": m[:, 9]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--out", default=None); ap.add_argument("--title", default=None)
    ap.add_argument("--contour-s", type=float, default=2.0)
    a = ap.parse_args()
    mdl = load_model(a.model)
    mu_area = np.load(os.path.join(HERE, "mu_area.npy"))
    s = mdl["slip"]
    M0 = float(np.dot(mu_area, s)); Mw = (np.log10(M0) - 9.1) / 1.5
    print(f"{a.model}: M0 {M0:.3e} N m (Mw {Mw:.2f}); slip max {s.max():.2f} m at patch {s.argmax() + 1}, mean {s.mean():.2f} m, patches > 1 m: {(s > 1).sum()}, > 0.2 m: {(s > 0.2).sum()}")
    w = s > 0.3
    rk = np.radians(mdl["rake"])
    print(f"slip-weighted rake {np.degrees(np.arctan2(np.sum(s * np.sin(rk)), np.sum(s * np.cos(rk)))):.0f} deg; rise T1+T2 median {np.median((mdl['t1'] + mdl['t2'])[w]) if w.any() else np.nan:.2f} s on patches > 0.3 m; "
          f"t_rup {mdl['t_rup'].min():.1f}-{mdl['t_rup'].max():.1f} s (patches > 0.3 m: {mdl['t_rup'][w].max() if w.any() else np.nan:.1f} s)")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    widths = [p["nx"] * p["dx_km"] for p in PLANES]
    fig, axes = plt.subplots(2, len(PLANES), figsize=(1.0 + 0.32 * sum(widths), 9), gridspec_kw={"width_ratios": widths}, squeeze=False)
    vmax = max(s.max(), 0.1)
    for c, p in enumerate(PLANES):
        o, nx, ny, dx = p["patch_offset_0based"], p["nx"], p["ny"], float(p["dx_km"])
        sl = slice(o, o + nx * ny)
        g = lambda v: v[sl].reshape(ny, nx)
        Mp = float(np.dot(mu_area[sl], s[sl]))
        rk_p = np.radians(mdl["rake"][sl]); sp = s[sl]
        print(f"  plane {p['name']}: M0 {Mp:.3e} ({100 * Mp / M0:.0f} %), max slip {sp.max():.2f} m, slip-weighted rake {np.degrees(np.arctan2(np.sum(sp * np.sin(rk_p)), np.sum(sp * np.cos(rk_p)))):.0f}")
        x = (np.arange(nx) + 0.5) * dx; y = (np.arange(ny) + 0.5) * dx; X, Y = np.meshgrid(x, y)
        ax = axes[0, c]
        im = ax.pcolormesh(np.arange(nx + 1) * dx, np.arange(ny + 1) * dx, g(s), cmap="hot_r", vmin=0, vmax=vmax, shading="flat")
        try:
            cs = ax.contour(X, Y, g(mdl["t_rup"]), levels=np.arange(0, 60, a.contour_s), colors="c", linewidths=0.7); ax.clabel(cs, fmt="%g", fontsize=6)
        except Exception:
            pass
        sc = 1.2 * dx / vmax
        # rake vector in the plane: along strike (+x) and up-dip (-y on the plot since y = down dip)
        ax.quiver(X, Y, sc * g(s) * np.cos(np.radians(g(mdl["rake"]))), -sc * g(s) * np.sin(np.radians(g(mdl["rake"]))), angles="xy", scale_units="xy", scale=1, color="k", width=0.004)
        hyp = p.get("hypocenter")
        if hyp and 1 <= hyp["cell_ix_1based"] <= nx:
            ax.plot((hyp["cell_ix_1based"] - 0.5) * dx, (hyp["cell_iy_1based"] - 0.5) * dx, "*", color="lime", ms=14, mec="k")
        ax.invert_yaxis(); ax.set_aspect("equal")
        ax.set_title(f"{p['name']}: strike {p['strike_deg']:.0f} dip {p['dip_deg']:.0f}; M0 {Mp:.2e} ({100 * Mp / M0:.0f} %), max {sp.max():.1f} m", fontsize=9)
        ax.set_xlabel(f"along strike ({p['strike_deg']:.0f} deg) [km]"); ax.set_ylabel("down dip [km]")
        ax2 = axes[1, c]
        im2 = ax2.pcolormesh(np.arange(nx + 1) * dx, np.arange(ny + 1) * dx, g(mdl["t1"] + mdl["t2"]), cmap="viridis", vmin=0, vmax=max((mdl["t1"] + mdl["t2"]).max(), 0.1), shading="flat")
        ax2.invert_yaxis(); ax2.set_aspect("equal"); ax2.set_title("rise time T1 + T2 [s]", fontsize=9); ax2.set_xlabel("along strike [km]")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="slip [m]"); fig.colorbar(im2, ax=axes[1].tolist(), shrink=0.8, label="rise [s]")
    fig.suptitle(f"{a.title or os.path.basename(a.model)}: slip, rake vectors, rupture time contours every {a.contour_s:g} s; M0 {M0:.2e} N m, Mw {Mw:.2f}", fontsize=10)
    out = a.out or os.path.splitext(a.model)[0] + ".png"
    fig.savefig(out, dpi=130); print(f"wrote {out}")


if __name__ == "__main__":
    main()
