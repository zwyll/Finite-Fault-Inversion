#!/usr/bin/env python
"""
Convert TSMIP/GDMS strong-motion records (TSPAIR ASCII, counts, 100 sps) into the observed-velocity
vector of the finite-fault inversion code, in the station/component/time order of the Hercules
Green's-function kernels (kernel_manifest.json: station_order, components E, N, Z(up), dt, n_points).

Per channel:
  1. pick the record segment that covers [origin - pre_s, origin + window_s + 2 s]; otherwise the
     station is excluded (zeros are written so the trace indexing stays identical to the kernels);
  2. counts -> acceleration [m/s^2] with the GDMSResp 'Constant' of that channel;
  3. remove the pre-event mean (window [origin - pre_s, origin - pre_gap_s]);
  4. integrate to velocity (trapezoid) and remove the linear trend fitted on the pre-event velocity;
  5. anti-alias + resample 100 sps -> 1/dt (resample_poly, exact 2/3 for dt = 0.015 s), then cubic
     interpolation onto t_k = origin + k*dt, k = 0..n_points-1 (t = 0 is the origin time, like the GFs);
  6. write the raw (unfiltered) vector for the inversion code, which band-passes data and GFs
     identically, plus a band-passed copy (same Butterworth/filtfilt as the code) for inspection.

Usage (Horizon, pygmt env):
  python process_tsmip.py --data-dir observed/raw/Hualien0403 --resp observed/raw/GDMSResp.txt \
      --manifest recip_runs/kernels/kernel_manifest.json --out-dir observed/processed
"""
import argparse
import csv
import glob
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.signal import butter, resample_poly, sosfiltfilt

COMP_CHANNEL = {"E": "HLE", "N": "HLN", "Z": "HLZ"}
HEADER_RE = re.compile(r"TIMESERIES\s+(\S+),\s*(\d+)\s+samples,\s*([\d.]+)\s+sps,\s*(\S+),\s*TSPAIR")


def parse_iso(s):
    s = s.strip().rstrip("Z")
    if "." in s:
        head, frac = s.split(".")
        frac = (frac + "000000")[:6]
        s = f"{head}.{frac}"
        fmt = "%Y-%m-%dT%H:%M:%S.%f"
    else:
        fmt = "%Y-%m-%dT%H:%M:%S"
    return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)


def read_resp(path):
    """GDMSResp.txt -> {(station, channel): dict(lat, lon, elev, constant, start, end)}"""
    out = {}
    with open(path) as fh:
        header = fh.readline().split()
        for line in fh:
            p = line.split()
            if len(p) < len(header):
                continue
            row = dict(zip(header, p))
            out[(row["Station"], row["Channel"])] = {
                "lat": float(row["Latitude"]), "lon": float(row["Longitude"]), "elev": float(row["Elevation"]),
                "constant": float(row["Constant"]), "start": row["Start_time"], "end": row["End_time"],
            }
    return out


def read_segment(path):
    with open(path) as fh:
        hdr = fh.readline()
    m = HEADER_RE.search(hdr)
    if not m:
        raise ValueError(f"bad TSPAIR header in {path}: {hdr.strip()}")
    n_hdr, sps, t0 = int(m.group(2)), float(m.group(3)), parse_iso(m.group(4))
    data = np.loadtxt(path, skiprows=1, usecols=1, dtype=np.float64)
    if data.size != n_hdr:
        raise ValueError(f"{path}: header says {n_hdr} samples, file has {data.size}")
    return t0, sps, data


def design_filter(dt, lowpass_hz, highpass_hz, order):
    nyq = 0.5 / dt
    if highpass_hz and highpass_hz > 0:
        return butter(order, [highpass_hz / nyq, lowpass_hz / nyq], btype="bandpass", output="sos")
    return butter(order, lowpass_hz / nyq, btype="lowpass", output="sos")


def process_channel(files, const, origin, pre_s, pre_gap_s, window_s, dt, n_points, up=2, down=3):
    """Return dict with velocity on the kernel time grid and QC numbers, or {'ok': False, 'reason': ...}."""
    need_start = origin - timedelta(seconds=pre_s)
    need_end = origin + timedelta(seconds=window_s + 2.0)
    segs = []
    for f in files:
        t0, sps, data = read_segment(f)
        segs.append((t0, sps, data, f))
    cover = [s for s in segs if s[0] <= need_start and s[0] + timedelta(seconds=(len(s[2]) - 1) / s[1]) >= need_end]
    if not cover:
        spans = "; ".join(f"{s[0].strftime('%H:%M:%S')}+{(len(s[2]) - 1) / s[1]:.0f}s" for s in segs)
        return {"ok": False, "reason": f"no segment covers origin-{pre_s:.0f}s..origin+{window_s + 2:.0f}s (have {spans})"}
    t0, sps, counts, fname = cover[0]
    if abs(sps * dt * up / down - 1.0) > 1e-9:
        raise ValueError(f"{fname}: {sps} sps cannot be resampled to dt={dt} with {up}/{down}")
    dt_in = 1.0 / sps
    t_rel = (t0 - origin).total_seconds() + np.arange(counts.size) * dt_in   # seconds relative to origin
    pre = (t_rel >= -pre_s) & (t_rel <= -pre_gap_s)
    acc = counts * const
    acc_mean = float(acc[pre].mean())
    acc = acc - acc_mean
    vel = cumulative_trapezoid(acc, dx=dt_in, initial=0.0)
    # baseline: linear trend of the pre-event velocity, removed from the whole trace
    p = np.polyfit(t_rel[pre], vel[pre], 1)
    vel = vel - np.polyval(p, t_rel)
    # anti-alias + resample to 1/dt, then cubic interpolation onto the kernel grid
    vel_rs = resample_poly(vel, up, down)
    t_rs = t_rel[0] + np.arange(vel_rs.size) * dt
    t_out = np.arange(n_points) * dt
    spl = CubicSpline(t_rs, vel_rs)
    v_out = spl(t_out)
    # pre-event noise on the same grid (for SNR)
    t_pre = np.arange(-pre_s, -pre_gap_s, dt)
    v_pre = spl(t_pre)
    return {
        "ok": True, "file": Path(fname).name, "v": v_out, "v_pre": v_pre,
        "pga_mps2": float(np.max(np.abs(acc[(t_rel >= 0) & (t_rel <= window_s)]))),
        "acc_pre_mean_mps2": acc_mean, "counts_absmax": float(np.max(np.abs(counts))),
        "baseline_slope_mps2": float(p[0]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--resp", required=True)
    ap.add_argument("--manifest", required=True, help="kernel_manifest.json (station_order, dt_s, n_points)")
    ap.add_argument("--origin", default="2024-04-02T23:58:11.228", help="origin time UTC = t of the kernels' time zero")
    ap.add_argument("--pre-s", type=float, default=60.0, help="pre-event window length before the origin [s]")
    ap.add_argument("--pre-gap-s", type=float, default=5.0, help="pre-event window ends this long before the origin [s]")
    ap.add_argument("--lowpass", type=float, default=1.0)
    ap.add_argument("--highpass", type=float, default=0.05, help="0 = low-pass only (filtered copy and SNR)")
    ap.add_argument("--filter-order", type=int, default=4)
    ap.add_argument("--exclude", default="", help="comma-separated stations to exclude in addition to coverage failures")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    man = json.loads(Path(args.manifest).read_text())
    stations = list(man["station_order"])
    comps = list(man["component_order"])
    dt, n_points = float(man["dt_s"]), int(man["n_points"])
    window_s = n_points * dt
    origin = parse_iso(args.origin)
    resp = read_resp(args.resp)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    extra_excl = {s for s in args.exclude.split(",") if s}

    sos = design_filter(dt, args.lowpass, args.highpass, args.filter_order)
    n_tr = len(stations) * len(comps)
    V_raw = np.zeros((len(stations), len(comps), n_points))
    V_bp = np.zeros_like(V_raw)
    used = np.zeros(len(stations), dtype=bool)
    qc_rows, excluded = [], []
    for i, st in enumerate(stations):
        res, reasons = {}, []
        for c in comps:
            ch = COMP_CHANNEL[c]
            files = sorted(glob.glob(str(Path(args.data_dir) / f"TW.{st}.10.{ch}.D.*.xy")))
            if not files:
                reasons.append(f"{c}: no file")
                continue
            key = (st, ch)
            if key not in resp:
                reasons.append(f"{c}: no response constant")
                continue
            r = process_channel(files, resp[key]["constant"], origin, args.pre_s, args.pre_gap_s, window_s, dt, n_points)
            if not r["ok"]:
                reasons.append(f"{c}: {r['reason']}")
                continue
            res[c] = r
        ok = len(res) == len(comps) and st not in extra_excl
        if st in extra_excl:
            reasons.append("excluded by request")
        row = {"station": st, "used": int(ok), "reason": " | ".join(reasons),
               "lat": resp.get((st, "HLZ"), {}).get("lat"), "lon": resp.get((st, "HLZ"), {}).get("lon")}
        if ok:
            used[i] = True
            for j, c in enumerate(comps):
                V_raw[i, j] = res[c]["v"]
                V_bp[i, j] = sosfiltfilt(sos, res[c]["v"])
                noise = sosfiltfilt(sos, np.concatenate([res[c]["v_pre"], res[c]["v"]]))[: res[c]["v_pre"].size]
                row[f"pga_{c}_mps2"] = res[c]["pga_mps2"]
                row[f"pgv_raw_{c}_mps"] = float(np.max(np.abs(res[c]["v"])))
                row[f"pgv_bp_{c}_mps"] = float(np.max(np.abs(V_bp[i, j])))
                row[f"noise_bp_{c}_mps"] = float(np.sqrt(np.mean(noise ** 2)))
                row[f"snr_bp_{c}"] = row[f"pgv_bp_{c}_mps"] / max(row[f"noise_bp_{c}_mps"], 1e-12)
                row[f"counts_absmax_{c}"] = res[c]["counts_absmax"]
                row[f"baseline_slope_{c}_mps2"] = res[c]["baseline_slope_mps2"]
        else:
            excluded.append(st)
        qc_rows.append(row)
        print(f"{st}: {'used' if ok else 'EXCLUDED'} {row['reason']}" +
              (f"  PGA {max(row[f'pga_{c}_mps2'] for c in comps):.3f} m/s2, PGV(bp) {max(row[f'pgv_bp_{c}_mps'] for c in comps):.4f} m/s, "
               f"min SNR {min(row[f'snr_bp_{c}'] for c in comps):.0f}" if ok else ""))

    flat_raw = V_raw.reshape(n_tr * n_points)
    flat_bp = V_bp.reshape(n_tr * n_points)
    np.savetxt(out / "obs_velocity_raw.txt", flat_raw, fmt="%.9e")
    tag = f"bp{args.highpass:g}-{args.lowpass:g}Hz" if args.highpass > 0 else f"lp{args.lowpass:g}Hz"
    np.savetxt(out / f"obs_velocity_{tag}.txt", flat_bp, fmt="%.9e")
    np.savez(out / "obs_velocity.npz", v_raw=V_raw.astype(np.float32), v_bp=V_bp.astype(np.float32),
             stations=np.array(stations), components=np.array(comps), used=used, dt=dt, origin=args.origin,
             filter=tag)
    (out / "excluded_stations.txt").write_text("\n".join(excluded) + ("\n" if excluded else ""))
    (out / "stations_used.txt").write_text("\n".join(s for s, u in zip(stations, used) if u) + "\n")
    keys = sorted({k for r in qc_rows for k in r}, key=lambda k: (k not in ("station", "used", "reason", "lat", "lon"), k))
    with open(out / "processing_qc.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(qc_rows)
    prov = {"origin_utc": args.origin, "dt_s": dt, "n_points": n_points, "window_s": window_s,
            "pre_event_window_s": [-args.pre_s, -args.pre_gap_s], "filter": {"type": "butterworth sos, sosfiltfilt (zero phase)",
            "order": args.filter_order, "lowpass_hz": args.lowpass, "highpass_hz": args.highpass},
            "stations_total": len(stations), "stations_used": int(used.sum()), "excluded": excluded,
            "trace_order": "station (kernel_manifest station_order) x component (E,N,Z up) x time; excluded stations are zero",
            "units": "m/s", "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "processing_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(f"\n{used.sum()} of {len(stations)} stations used; excluded: {' '.join(excluded) or 'none'}")
    print(f"wrote {out/'obs_velocity_raw.txt'} ({n_tr * n_points} values), {out/('obs_velocity_' + tag + '.txt')}, "
          f"obs_velocity.npz, processing_qc.csv, excluded_stations.txt, stations_used.txt")

    if not args.no_figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        hyp = (23.819, 121.562)
        dist = np.array([np.hypot((r["lat"] - hyp[0]) * 111.0, (r["lon"] - hyp[1]) * 111.0 * np.cos(np.radians(hyp[0])))
                         if r["lat"] is not None else np.nan for r in qc_rows])
        order = np.argsort(dist)
        t = np.arange(n_points) * dt
        fig, axes = plt.subplots(1, len(comps), figsize=(6 * len(comps), 0.28 * len(stations) + 2), sharey=True)
        for j, c in enumerate(comps):
            ax = axes[j]
            for k, i in enumerate(order):
                if not used[i]:
                    ax.text(1.0, k, f"{stations[i]} excluded", fontsize=6, color="0.5", va="center")
                    continue
                v = V_bp[i, j]
                ax.plot(t, k + 0.45 * v / max(np.abs(v).max(), 1e-12), lw=0.5, color="k")
                ax.text(-1.0, k, f"{stations[i]} {dist[i]:.0f}km {np.abs(v).max()*100:.1f}", fontsize=6, ha="right", va="center")
            ax.set_title(f"{c}  velocity, {tag}, normalised per trace (label: cm/s)")
            ax.set_xlabel("time after origin [s]")
            ax.set_xlim(-18, window_s)
            ax.set_yticks([])
        axes[0].set_ylabel("stations by epicentral distance")
        fig.tight_layout()
        fig.savefig(out / "record_section.png", dpi=130)
        print(f"wrote {out/'record_section.png'}")


if __name__ == "__main__":
    main()
