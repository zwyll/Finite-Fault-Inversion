#!/usr/bin/env python
"""
Plot an inverted model file (sa_inversion output: lat lon depth slip_cm rake strike dip t_rup t1 t2)
on the 15 x 15 USGS patch grid: slip with rake vectors and rupture-time contours, rise time, and
print moment / Mw / slip statistics. Optionally compare with the USGS model in fault_model.txt.
  ~/venvs/ffi/bin/python plot_model.py runs/run01_default/final_model_hualien2024_1hz.txt [--out fig.png]
"""
import argparse
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NX, NY, DX = 15, 15, 7.0
# v2 planes: take the grid from kernel_manifest.json in the current directory when it carries a plane
try:
    import json as _json
    _m = _json.load(open("kernel_manifest.json"))
    _g = _m.get("subfault_grid", {})
    if _g.get("nx_along_strike") and _g.get("ny_down_dip"):
        NX, NY = int(_g["nx_along_strike"]), int(_g["ny_down_dip"])
    if _m.get("plane_meta"):
        DX = float(_m["plane_meta"].get("dx_km", DX))
    PLANE = _m.get("plane", "usgs")
except Exception:
    PLANE = "usgs"


def load_model(path):
    m = np.loadtxt(path)
    return {"lat": m[:, 0], "lon": m[:, 1], "depth": m[:, 2], "slip": m[:, 3] / 100.0, "rake": m[:, 4],
            "t_rup": m[:, 7], "t1": m[:, 8], "t2": m[:, 9]}


def grid(v):
    return v.reshape(NY, NX)  # row = down-dip index iy (top row = shallowest), col = along strike ix (SW -> NE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", default=None)
    ap.add_argument("--title", default=None)
    a = ap.parse_args()
    mdl = load_model(a.model)
    mu_area = np.load(os.path.join(HERE, "mu_area.npy"))
    fm = np.loadtxt(os.path.join(HERE, "fault_model.txt"), skiprows=14)          # index lon lat depth ix iy slip rake t_rup t1 t2
    usgs = fm if (NX, NY) == (15, 15) and PLANE == "usgs" else None
    hyp = (5, 6)
    if _m.get("plane_meta") and _m["plane_meta"].get("hypocenter"):
        hyp = (int(_m["plane_meta"]["hypocenter"]["cell_ix_1based"]), int(_m["plane_meta"]["hypocenter"]["cell_iy_1based"]))
    M0 = float(np.dot(mu_area, mdl["slip"]))
    Mw = (np.log10(M0) - 9.1) / 1.5
    s = mdl["slip"]
    if usgs is not None:
        M0u = float(np.dot(mu_area, usgs[:, 6]))
        print(f"{a.model}: M0 {M0:.3e} N m (Mw {Mw:.2f}); USGS with the same rigidities {M0u:.3e} (Mw {(np.log10(M0u) - 9.1) / 1.5:.2f})")
    else:
        print(f"{a.model}: M0 {M0:.3e} N m (Mw {Mw:.2f}); plane {PLANE} {NX}x{NY}")
    print(f"slip max {s.max():.2f} m at patch {s.argmax() + 1}, mean {s.mean():.2f} m, patches > 1 m: {(s > 1).sum()}, > 0.2 m: {(s > 0.2).sum()}")
    w = s > 0.5
    print(f"slip-weighted rake {np.degrees(np.arctan2(np.sum(s * np.sin(np.radians(mdl['rake']))), np.sum(s * np.cos(np.radians(mdl['rake']))))):.0f} deg; "
          f"rise T1+T2 median {np.median((mdl['t1'] + mdl['t2'])[w]) if w.any() else np.nan:.1f} s on patches > 0.5 m; "
          f"t_rup {mdl['t_rup'].min():.1f}-{mdl['t_rup'].max():.1f} s")
    cent = np.array([np.sum(s * fm[:, 4]) / s.sum(), np.sum(s * fm[:, 5]) / s.sum()])
    msg = f"slip centroid at (ix, iy) = ({cent[0]:.1f}, {cent[1]:.1f}); hypocentre cell {hyp}"
    if usgs is not None:
        msg += f"; USGS centroid ({np.sum(usgs[:, 6] * usgs[:, 4]) / usgs[:, 6].sum():.1f}, {np.sum(usgs[:, 6] * usgs[:, 5]) / usgs[:, 6].sum():.1f})"
    print(msg)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = (np.arange(NX) + 0.5) * DX
    y = (np.arange(NY) + 0.5) * DX
    X, Y = np.meshgrid(x, y)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, (slipv, rakev, trup, ttl) in zip(axes[0], [(mdl["slip"], mdl["rake"], mdl["t_rup"], a.title or os.path.basename(a.model)),
                                                       ((usgs[:, 6], usgs[:, 7], usgs[:, 8], "USGS us7000m9g4 model") if usgs is not None else
                                                        (mdl["slip"], mdl["rake"], mdl["t_rup"], f"plane {PLANE}: same model, rupture-time contours every 2 s"))]):
        im = ax.pcolormesh(np.arange(NX + 1) * DX, np.arange(NY + 1) * DX, grid(slipv), cmap="hot_r", vmin=0, vmax=max(slipv.max(), 0.1), shading="flat")
        cs = ax.contour(X, Y, grid(trup), levels=np.arange(0, 80, 5 if (usgs is not None or ttl.startswith("USGS") or ax is axes[0][0]) else 2), colors="c", linewidths=0.7)
        ax.clabel(cs, fmt="%d", fontsize=6)
        sc = 2.5 / max(slipv.max(), 1e-6)
        ax.quiver(X, Y, sc * slipv * np.cos(np.radians(rakev)), sc * slipv * np.sin(np.radians(rakev)),
                  angles="xy", scale_units="xy", scale=1, color="k", width=0.003)
        ax.plot((hyp[0] - 0.5) * DX, (hyp[1] - 0.5) * DX, "*", color="lime", ms=14, mec="k")
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_xlabel("along strike SW -> NE [km]")
        ax.set_ylabel("down dip [km]")
        M = float(np.dot(mu_area, slipv))
        ax.set_title(f"{ttl}\nslip [m], rake vectors, rupture time [s]; M0 {M:.2e} N m, Mw {(np.log10(M) - 9.1) / 1.5:.2f}", fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.8, label="slip [m]")
    ax = axes[1, 0]
    im = ax.pcolormesh(np.arange(NX + 1) * DX, np.arange(NY + 1) * DX, grid(mdl["t1"] + mdl["t2"]), cmap="viridis", shading="flat")
    ax.invert_yaxis(); ax.set_aspect("equal"); ax.set_title("rise time T1 + T2 [s]", fontsize=9); fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_xlabel("along strike [km]"); ax.set_ylabel("down dip [km]")
    ax = axes[1, 1]
    im = ax.pcolormesh(np.arange(NX + 1) * DX, np.arange(NY + 1) * DX, grid(mdl["rake"]), cmap="twilight", vmin=-180, vmax=180, shading="flat")
    ax.invert_yaxis(); ax.set_aspect("equal"); ax.set_title("rake [deg] (USGS: 60-100)", fontsize=9); fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_xlabel("along strike [km]"); ax.set_ylabel("down dip [km]")
    fig.tight_layout()
    out = a.out or os.path.splitext(a.model)[0] + ".png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
