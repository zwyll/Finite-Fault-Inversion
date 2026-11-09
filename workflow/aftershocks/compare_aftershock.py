#!/usr/bin/env python
"""
Station-by-station, band-by-band comparison of recorded aftershock velocities with the reciprocal point-source
synthetics (recip_point_source.py), to measure the 3-D velocity model's travel-time and amplitude error.

  python compare_aftershock.py --obs <processed dir with obs_velocity_raw.txt + excluded_stations.txt> \
         --syn syn_us6000mt0r_rec427.npz [--syn-alt syn_us6000mt0r_rec257.npz ...] --tag us6000mt0r

  python compare_aftershock.py --obs-npz syn_us6000mt0r_rec427.npz --syn syn_us6000mt0r_rec257.npz --tag loc_test
         (synthetic-vs-synthetic: what a 5 km source mislocation looks like, and whether the dipole fit removes it)

Per station and band (default 0.05-0.25, 0.25-0.5, 0.5-1.0 Hz): time shift of the best cross-correlation of the
3-component synthetic against the data within +-max_shift s (positive = synthetic must be delayed, i.e. the model is
too fast), the correlation at that shift, the amplitude ratio (syn/obs RMS over the signal window) and the
zero-shift correlation.  A rigid-body fit  dt_i = c + s . (unit vector source->station) * D  removes the part of the
shifts explained by an origin-time error and a horizontal mislocation (D km along the fitted direction); the residual
shifts are the path term.
"""
import argparse
import json
import os

import numpy as np
from scipy.signal import butter, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__))
R_EARTH_KM = 6371.0


def bandpass(x, dt, lo, hi, order=4):
    sos = butter(order, [lo, hi], btype="bandpass", fs=1.0 / dt, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def xcorr_shift(a, b, max_lag):
    """Lag (samples) maximising sum over components of the normalised cross-correlation of a (syn) against b (obs);
    positive lag = a must be shifted later to match b."""
    lags = np.arange(-max_lag, max_lag + 1)
    best, best_lag, c0 = -2.0, 0, 0.0
    na = np.sqrt(np.sum(a * a)); nb = np.sqrt(np.sum(b * b))
    if na == 0 or nb == 0:
        return 0, 0.0, 0.0
    for lag in lags:
        if lag >= 0:
            c = np.sum(a[:, : a.shape[1] - lag] * b[:, lag:])
        else:
            c = np.sum(a[:, -lag:] * b[:, : b.shape[1] + lag])
        c /= na * nb
        if lag == 0:
            c0 = c
        if c > best:
            best, best_lag = c, lag
    return best_lag, best, c0


def fas_ratio(x, y, dt, lo, hi):
    """geometric mean over the band and the given components of |X(f)| / |Y(f)|"""
    f = np.fft.rfftfreq(x.shape[-1], dt); m = (f >= lo) & (f <= hi)
    X = np.abs(np.fft.rfft(x, axis=-1))[..., m]; Y = np.abs(np.fft.rfft(y, axis=-1))[..., m]
    return float(np.exp(np.mean(np.log(np.maximum(X, 1e-30)) - np.log(np.maximum(Y, 1e-30)))))


def duration(x, dt):
    e = np.cumsum(np.sum(x ** 2, axis=0)) * dt
    if e[-1] <= 0:
        return np.nan
    e /= e[-1]
    return float((np.searchsorted(e, 0.95) - np.searchsorted(e, 0.05)) * dt)


def pgv_h(x):
    return float(np.sqrt(np.abs(x[0]).max() * np.abs(x[1]).max()))


def load_obs_dir(path, n_sta, n_t):
    d = np.loadtxt(os.path.join(path, "obs_velocity_raw.txt")).reshape(n_sta, 3, n_t)
    excl = set()
    p = os.path.join(path, "excluded_stations.txt")
    if os.path.exists(p):
        excl = {s.strip() for s in open(p) if s.strip()}
    return d, excl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--syn", required=True)
    ap.add_argument("--obs", help="processed observation directory (process_tsmip.py output)")
    ap.add_argument("--obs-npz", help="use another synthetic file as the 'data' (location sensitivity test)")
    ap.add_argument("--bands", default="0.05-0.25,0.25-0.5,0.5-1.0")
    ap.add_argument("--max-shift", type=float, default=4.0)
    ap.add_argument("--window", default="0,90", help="start,end [s] after the origin for the comparison")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--stations-csv", default=os.path.join(HERE, "..", "..", "hercules_gf", "build_v2", "stations.csv"))
    a = ap.parse_args()

    S = np.load(a.syn)
    v_syn = S["v"].astype(np.float64); dt = float(S["dt"]); names = [str(s) for s in S["stations"]]
    n_sta, _, n_t = v_syn.shape
    src = json.loads(str(S["receiver"]))
    if a.obs_npz:
        O = np.load(a.obs_npz); v_obs = O["v"].astype(np.float64); excl = set()
    else:
        v_obs, excl = load_obs_dir(a.obs, n_sta, n_t)
    import csv
    st = {r["name"]: r for r in csv.DictReader(open(a.stations_csv))}
    lat_s, lon_s = float(src["lat"]), float(src["lon"])
    bands = [tuple(float(x) for x in b.split("-")) for b in a.bands.split(",")]
    i0, i1 = (int(float(x) / dt) for x in a.window.split(","))
    max_lag = int(round(a.max_shift / dt))

    rows = []
    for m, nm in enumerate(names):
        if nm in excl or not np.any(v_obs[m]):
            continue
        la, lo = float(st[nm]["lat"]), float(st[nm]["lon"])
        dx_e = np.radians(lo - lon_s) * R_EARTH_KM * np.cos(np.radians(lat_s))
        dx_n = np.radians(la - lat_s) * R_EARTH_KM
        dist = np.hypot(dx_e, dx_n); az = np.degrees(np.arctan2(dx_e, dx_n)) % 360
        row = {"station": nm, "dist_km": dist, "az_deg": az}
        for lo_f, hi_f in bands:
            o = bandpass(v_obs[m], dt, lo_f, hi_f)[:, i0:i1]
            s = bandpass(v_syn[m], dt, lo_f, hi_f)[:, i0:i1]
            lag, cc, cc0 = xcorr_shift(s, o, max_lag)
            key = f"{lo_f:g}-{hi_f:g}"
            row[key] = {"shift_s": lag * dt, "cc": cc, "cc0": cc0,
                        "amp_ratio": float(np.sqrt(np.mean(s * s) / max(np.mean(o * o), 1e-30))),
                        "fas_h": fas_ratio(s[:2], o[:2], dt, lo_f, hi_f), "fas_z": fas_ratio(s[2:], o[2:], dt, lo_f, hi_f),
                        "pgv_h": pgv_h(s) / max(pgv_h(o), 1e-30), "pgv_z": float(np.abs(s[2]).max() / max(np.abs(o[2]).max(), 1e-30)),
                        "dur_ratio": duration(s, dt) / max(duration(o, dt), 1e-6)}
        rows.append(row)

    # rigid-body (origin time + horizontal mislocation) fit per band, weighted by cc
    summary = {}
    for lo_f, hi_f in bands:
        key = f"{lo_f:g}-{hi_f:g}"
        good = [r for r in rows if r[key]["cc"] > 0.5]
        # amplitude / duration medians over ALL compared stations (log-median), independent of the cc selection
        amp = {k + "_median_all": float(np.exp(np.median(np.log([r[key][k] for r in rows if np.isfinite(r[key][k]) and r[key][k] > 0]))))
               for k in ("fas_h", "fas_z", "pgv_h", "pgv_z", "dur_ratio", "amp_ratio")}
        amp["n_all"] = len(rows)
        if len(good) < 6:
            summary[key] = {"n_used": len(good), **amp}
            continue
        az = np.radians([r["az_deg"] for r in good]); t = np.array([r[key]["shift_s"] for r in good])
        w = np.array([r[key]["cc"] for r in good])
        # dt_i = c + a*sin(az) + b*cos(az): a source shifted by (dE, dN) km changes the travel time by -(dE sin az + dN cos az)/v
        A = np.column_stack([np.ones_like(az), np.sin(az), np.cos(az)])
        coef, *_ = np.linalg.lstsq(A * w[:, None], t * w, rcond=None)
        resid = t - A @ coef
        v_app = 3.5  # km/s apparent S slowness scale for converting the dipole to km
        summary[key] = {"n_used": len(good), "origin_shift_s": float(coef[0]),
                        "mislocation_km_E_N": [float(-coef[1] * v_app), float(-coef[2] * v_app)],
                        "shift_rms_raw_s": float(np.sqrt(np.mean(t ** 2))), "shift_rms_resid_s": float(np.sqrt(np.mean(resid ** 2))),
                        "median_cc": float(np.median(w)), "median_amp_ratio": float(np.median([r[key]["amp_ratio"] for r in good])),
                        "median_abs_shift_s": float(np.median(np.abs(t))), **amp}
        for r, rr in zip(good, resid):
            r[key]["shift_resid_s"] = float(rr)

    out = os.path.join(HERE, f"compare_{a.tag}")
    json.dump({"syn": a.syn, "obs": a.obs or a.obs_npz, "source": src, "bands": bands, "summary": summary, "stations": rows},
              open(out + ".json", "w"), indent=1)
    print(f"{a.tag}: {len(rows)} stations; source {src['plane']} sf{src['subfault']} ({lat_s:.3f}, {lon_s:.3f})")
    for key, s in summary.items():
        if "origin_shift_s" in s:
            print(f"  {key} Hz: n {s['n_used']}, median |shift| {s['median_abs_shift_s']:.2f} s, rms {s['shift_rms_raw_s']:.2f} -> "
                  f"{s['shift_rms_resid_s']:.2f} s after removing origin {s['origin_shift_s']:+.2f} s + mislocation "
                  f"({s['mislocation_km_E_N'][0]:+.1f} E, {s['mislocation_km_E_N'][1]:+.1f} N) km; median cc {s['median_cc']:.2f}, "
                  f"amp ratio {s['median_amp_ratio']:.2f}")
        else:
            print(f"  {key} Hz: only {s['n_used']} stations with cc > 0.5")
        if "fas_h_median_all" in s:
            print(f"      all {s['n_all']} stations: FAS H {s['fas_h_median_all']:.2f} Z {s['fas_z_median_all']:.2f} | "
                  f"PGV H {s['pgv_h_median_all']:.2f} Z {s['pgv_z_median_all']:.2f} | duration {s['dur_ratio_median_all']:.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(bands), 3, figsize=(15, 3.6 * len(bands)))
    for ib, (lo_f, hi_f) in enumerate(bands):
        key = f"{lo_f:g}-{hi_f:g}"
        d = np.array([r["dist_km"] for r in rows]); sh = np.array([r[key]["shift_s"] for r in rows])
        cc = np.array([r[key]["cc"] for r in rows]); ar = np.array([r[key]["amp_ratio"] for r in rows])
        ok = cc > 0.5
        ax = axes[ib, 0]; ax.scatter(d[~ok], sh[~ok], c="0.7", s=14); sc = ax.scatter(d[ok], sh[ok], c=cc[ok], vmin=0.5, vmax=1, cmap="viridis", s=22)
        ax.axhline(0, color="k", lw=0.5); ax.set_ylabel("time shift syn->obs [s]"); ax.set_title(f"{key} Hz: shift vs distance (grey: cc<0.5)", fontsize=9)
        fig.colorbar(sc, ax=ax, label="cc")
        ax = axes[ib, 1]; az = np.array([r["az_deg"] for r in rows]); ax.scatter(az[~ok], sh[~ok], c="0.7", s=14); ax.scatter(az[ok], sh[ok], c=d[ok], cmap="plasma", s=22)
        if "origin_shift_s" in summary[key]:
            s_ = summary[key]; azf = np.linspace(0, 360, 181)
            ax.plot(azf, s_["origin_shift_s"] - s_["mislocation_km_E_N"][0] / 3.5 * np.sin(np.radians(azf)) - s_["mislocation_km_E_N"][1] / 3.5 * np.cos(np.radians(azf)), "r-", lw=1,
                    label=f"origin {s_['origin_shift_s']:+.2f} s, misloc ({s_['mislocation_km_E_N'][0]:+.1f}, {s_['mislocation_km_E_N'][1]:+.1f}) km")
            ax.legend(fontsize=7)
        ax.axhline(0, color="k", lw=0.5); ax.set_title("shift vs azimuth (colour: distance)", fontsize=9); ax.set_xlabel("azimuth [deg]")
        ax = axes[ib, 2]; ax.scatter(d, ar, c=np.where(ok, "C0", "0.7"), s=16); ax.set_yscale("log"); ax.axhline(1, color="k", lw=0.5)
        ax.set_title("amplitude ratio syn/obs (RMS)", fontsize=9); ax.set_xlabel("distance [km]")
    axes[-1, 0].set_xlabel("distance [km]")
    fig.suptitle(f"{a.tag}: reciprocal point source at {src['plane']} sf{src['subfault']} vs {'synthetic' if a.obs_npz else 'data'}", fontsize=10)
    fig.tight_layout(); fig.savefig(out + ".png", dpi=120)
    print(f"wrote {out}.json/.png")


if __name__ == "__main__":
    main()
