#!/usr/bin/env python
"""
Compare a Hercules broadband forward run (SRFH rupture, station velocity files in the solver frame) with
(1) the recorded 74-station data and (2) the 7 km kernel prediction of the same source (check_lf_consistency.py),
in amplitude-based metrics per band, plus the usual waveform metrics at 0.05-0.25 Hz.

  python compare_bb.py --stations <dir with station.N files> --obs <run dir with observed/obs_velocity_raw.txt + excluded_stations.txt> \
        --lf ../rupture_s6_dx1/lf_check_s6_dx1.npz --tag bb01

Bands (default): 0.05-0.25, 0.25-0.5, 0.5-1.0 Hz. Components: solver X/Y/Z rotated to true E, N, Up. Per station
and band: Fourier-amplitude-spectrum ratio syn/obs as geometric mean over the band and over the components,
separately for the horizontals (fas_ratio_h: E and N), the vertical (fas_ratio_z) and all three (fas_ratio, legacy);
PGV ratio as the geometric mean of the E and N peaks (pgv_ratio) and the vertical peak (pgv_z_ratio);
significant duration (5-95 % Arias of the three-component energy) ratio; for the lowest band the
cross-correlation/time shift (three components). Summary: median and log-std of each ratio (bias and
scatter, as in the SCEC BBP goodness of fit), separately for stations < 60 km and >= 60 km.
"""
import argparse
import csv
import json
import os

import numpy as np
from scipy.signal import butter, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__))


def load_hercules_stations(d, n_sta, n_t, dt, conv_deg):
    v = np.zeros((n_sta, 3, n_t))
    for i in range(n_sta):
        a = np.loadtxt(os.path.join(d, f"station.{i}"), comments="#")
        t, vx, vy, vz = a[:, 0], a[:, 4], a[:, 5], a[:, 6]
        assert abs(t[1] - t[0] - dt) < 1e-6, (t[1] - t[0], dt)
        n = min(n_t, len(t))
        c, s = np.cos(np.radians(conv_deg[i])), np.sin(np.radians(conv_deg[i]))
        # solver X = grid north, Y = grid east, Z = down; true E, N, Up
        v[i, 0, :n] = -s * vx[:n] + c * vy[:n]
        v[i, 1, :n] = c * vx[:n] + s * vy[:n]
        v[i, 2, :n] = -vz[:n]
    return v


def bp(x, dt, lo, hi):
    return sosfiltfilt(butter(4, [lo, hi], btype="bandpass", fs=1 / dt, output="sos"), x, axis=-1)


def fas_ratio(s, o, dt, lo, hi):
    n = s.shape[-1]
    f = np.fft.rfftfreq(n, dt)
    m = (f >= lo) & (f <= hi)
    S = np.abs(np.fft.rfft(s, axis=-1))[..., m]
    O = np.abs(np.fft.rfft(o, axis=-1))[..., m]
    return float(np.exp(np.mean(np.log(np.maximum(S, 1e-20)) - np.log(np.maximum(O, 1e-20)))))


def pgv_h(x):
    """geometric mean of the E and N peak velocities (x: (3, nt) in E, N, Up)"""
    return float(np.sqrt(np.abs(x[0]).max() * np.abs(x[1]).max()))


def duration(x, dt):
    e = np.cumsum(np.sum(x ** 2, axis=0)) * dt
    if e[-1] <= 0:
        return np.nan
    e /= e[-1]
    return float((np.searchsorted(e, 0.95) - np.searchsorted(e, 0.05)) * dt)


def xcorr(a, b, max_lag):
    best, lag_b = -2, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            c = np.sum(a[:, :a.shape[1] - lag] * b[:, lag:])
        else:
            c = np.sum(a[:, -lag:] * b[:, :b.shape[1] + lag])
        c /= np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-30
        if c > best:
            best, lag_b = c, lag
    return best, lag_b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", required=True)
    ap.add_argument("--obs", required=True)
    ap.add_argument("--lf", help="lf_check npz with syn_fine (kernel prediction) for the same source")
    ap.add_argument("--manifest", default=os.path.join(HERE, "..", "kernels_v2", "usgs", "kernel_manifest.json"))
    ap.add_argument("--stations-csv", default=os.path.join(HERE, "..", "..", "hercules_gf", "build_v2", "stations.csv"))
    ap.add_argument("--bands", default="0.05-0.25,0.25-0.5,0.5-1.0")
    ap.add_argument("--window", default="0,100")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    order, dt, n_t = man["station_order"], float(man["dt_s"]), int(man["n_points"])
    st = {r["name"]: r for r in csv.DictReader(open(a.stations_csv))}
    conv = np.array([float(st[s]["convergence_deg"]) for s in order])
    v_h = load_hercules_stations(a.stations, len(order), n_t, dt, conv)
    obs = np.loadtxt(os.path.join(a.obs, "observed", "obs_velocity_raw.txt")).reshape(len(order), 3, n_t)
    excl = {l.strip() for l in open(os.path.join(a.obs, "excluded_stations.txt")) if l.strip()}
    used = [i for i, s in enumerate(order) if s not in excl and np.any(obs[i])]
    lf = np.load(a.lf) if a.lf else None
    if lf is not None:
        lf_sta = [str(s) for s in lf["stations"]]
    # hypocentre distance for grouping
    hyp = (23.819, 121.562)
    dist = np.array([np.hypot((float(st[s]["lat"]) - hyp[0]) * 111.2, (float(st[s]["lon"]) - hyp[1]) * 111.2 * np.cos(np.radians(hyp[0]))) for s in order])
    i0, i1 = (int(float(x) / dt) for x in a.window.split(","))
    bands = [tuple(float(x) for x in b.split("-")) for b in a.bands.split(",")]
    rows = []
    for i in used:
        row = {"station": order[i], "dist_km": float(dist[i])}
        for lo, hi in bands:
            key = f"{lo:g}-{hi:g}"
            o = bp(obs[i], dt, lo, hi)[:, i0:i1]; s = bp(v_h[i], dt, lo, hi)[:, i0:i1]
            r = {"fas_ratio": fas_ratio(s, o, dt, lo, hi),
                 "fas_ratio_h": fas_ratio(s[:2], o[:2], dt, lo, hi), "fas_ratio_z": fas_ratio(s[2:], o[2:], dt, lo, hi),
                 "pgv_ratio": pgv_h(s) / max(pgv_h(o), 1e-20),
                 "pgv_z_ratio": float(np.abs(s[2]).max() / max(np.abs(o[2]).max(), 1e-20)),
                 "pgv_max3_ratio": float(np.abs(s).max() / max(np.abs(o).max(), 1e-20)),
                 "dur_ratio": float(duration(s, dt) / max(duration(o, dt), 1e-6))}
            if lo <= 0.06:
                cc, lag = xcorr(s, o, int(4 / dt)); r["cc"] = float(cc); r["shift_s"] = lag * dt
                r["vr"] = float(1 - np.sum((o - s) ** 2) / np.sum(o ** 2))
            if lf is not None and order[i] in lf_sta and hi <= 0.26:     # the kernel prediction is band-limited to 0.05-0.25 Hz
                k = lf_sta.index(order[i])
                sk = bp(lf["syn_fine"][k].astype(float), dt, lo, hi)[:, i0:i1]
                r["hercules_over_kernel_fas"] = fas_ratio(s, sk, dt, lo, hi)
                r["hercules_vs_kernel_cc"] = float(xcorr(s, sk, int(2 / dt))[0])
            row[key] = r
        rows.append(row)
    summary = {}
    for lo, hi in bands:
        key = f"{lo:g}-{hi:g}"
        for grp, sel in (("all", lambda r: True), ("<60km", lambda r: r["dist_km"] < 60), (">=60km", lambda r: r["dist_km"] >= 60)):
            rr = [r[key] for r in rows if sel(r)]
            if not rr:
                continue
            g = lambda k: np.array([x[k] for x in rr if k in x and np.isfinite(x[k])])
            d = {"n": len(rr)}
            for k in ("fas_ratio", "fas_ratio_h", "fas_ratio_z", "pgv_ratio", "pgv_z_ratio", "pgv_max3_ratio", "dur_ratio", "hercules_over_kernel_fas"):
                vals = g(k)
                if len(vals):
                    d[k + "_median"] = float(np.exp(np.median(np.log(vals)))); d[k + "_logstd"] = float(np.std(np.log(vals)))
            for k in ("cc", "vr", "hercules_vs_kernel_cc", "shift_s"):
                vals = g(k)
                if len(vals):
                    d[k + "_median"] = float(np.median(vals))
            summary[f"{key}|{grp}"] = d
    out = os.path.join(a.stations, "..", "..", f"compare_{a.tag}") if not os.access(HERE, os.W_OK) else os.path.join(HERE, f"compare_{a.tag}")
    json.dump({"tag": a.tag, "stations_dir": a.stations, "summary": summary, "stations": rows}, open(out + ".json", "w"), indent=1)
    print(f"{a.tag}: {len(rows)} stations")
    for k, d in summary.items():
        line = f"  {k:>16}: n {d['n']:2d}"
        for m, lab in (("fas_ratio_h", "fasH"), ("fas_ratio_z", "fasZ"), ("pgv_ratio", "pgvH"), ("dur_ratio", "dur")):
            if m + "_median" in d:
                line += f" | {lab} {d[m + '_median']:.2f} (logstd {d[m + '_logstd']:.2f})"
        for m in ("cc_median", "vr_median", "hercules_over_kernel_fas_median", "hercules_vs_kernel_cc_median"):
            if m in d:
                line += f" | {m.replace('_median', '')} {d[m]:.2f}"
        print(line)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = (("fas_ratio_h", "FAS ratio, horizontals (E,N)"), ("fas_ratio_z", "FAS ratio, vertical"),
              ("pgv_ratio", "PGV ratio, geomean(E,N)"), ("dur_ratio", "duration ratio"))
    fig, axes = plt.subplots(len(bands), len(panels), figsize=(5 * len(panels), 3.3 * len(bands)))
    for ib, (lo, hi) in enumerate(bands):
        key = f"{lo:g}-{hi:g}"
        d_ = np.array([r["dist_km"] for r in rows])
        for ic, (m, lab) in enumerate(panels):
            ax = axes[ib, ic]
            ax.scatter(d_, [r[key][m] for r in rows], s=16, c="C0", label="Hercules / data")
            if lf is not None and m == "fas_ratio_h":
                ax.scatter(d_, [r[key].get("hercules_over_kernel_fas", np.nan) for r in rows], s=12, c="C3", marker="x", label="Hercules / kernel pred.")
                ax.legend(fontsize=7)
            ax.set_yscale("log"); ax.axhline(1, color="k", lw=0.6); ax.set_ylim(0.05, 20)
            ax.set_title(f"{key} Hz: {lab}", fontsize=9)
            if ib == len(bands) - 1:
                ax.set_xlabel("hypocentral distance [km]")
    fig.suptitle(f"{a.tag}: Hercules forward run of the generated rupture vs 74-station data", fontsize=10)
    fig.tight_layout(); fig.savefig(out + ".png", dpi=120)
    np.savez(out + "_traces.npz", v_hercules=v_h.astype(np.float32), obs=obs.astype(np.float32), stations=order, dt=dt, used=used)
    print(f"wrote {out}.json/.png/_traces.npz")


if __name__ == "__main__":
    main()
