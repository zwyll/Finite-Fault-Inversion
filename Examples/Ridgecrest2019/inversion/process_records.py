#!/usr/bin/env python
"""
Convert the Ridgecrest strong-motion records (FDSN MiniSEED in counts + StationXML, and the CESMD CE records already in
m/s^2 from read_cesmd.py) into the observed-velocity vector of the finite-fault inversion code, in the station/component/time
order of the Hercules kernels (kernel_manifest.json: station_order, components E, N, Z(up), dt_s, n_points).

Per channel:
  1. counts -> acceleration [m/s^2] with the StationXML instrument sensitivity (the HN accelerometer responses are flat
     from DC to far above 1 Hz: poles at |s| ~ 1400-3500 rad/s), CE records are used as they are (CSMIP V2 corrected
     acceleration; NOTE: CGS band-passes them at 0.07-40 Hz, so they are not valid below ~0.08 Hz);
  2. pre-event mean removed (window [max(record start, origin - pre_s), origin - pre_gap_s] when it is >= min_pre_s long;
     CE records are already baseline-corrected and keep their zero when the pre-event window is too short);
  3. integration to velocity (trapezoid), linear trend of the pre-event velocity removed (mean only when the pre-event
     window is short);
  4. anti-aliased resampling to 1/dt (resample_poly with the exact rational ratio) and cubic interpolation onto
     t_k = origin + k*dt, k = 0..n_points-1 (t = 0 at the catalogue origin, like the kernels); where the record does not
     exist the trace is zero, with a cosine taper (taper_s) at a record end inside the window;
  5. the raw (unfiltered) vector for the inversion code, which band-passes data and kernels identically, plus a
     band-passed copy for inspection, QC table, exclusion list, record section.
A station is 'used' when every component covers [-min_pre_s, window_s] and the station is not excluded by --exclude /
--exclude-nets; all stations are written (zeros where excluded) so the trace indexing stays identical to the kernels.

Usage (venv ~/venvs/ffi):
  python process_records.py --event ci38457511 --origin 2019-07-06T03:19:53.04 --manifest kernels/all/kernel_manifest.json \
      --out-dir observed/m71 --exclude-nets CE
"""
import argparse
import csv
import json
import os
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
from obspy import UTCDateTime, read, read_inventory
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.signal import butter, resample_poly, sosfiltfilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COMP_SUFFIX = {"E": ("E", "2"), "N": ("N", "1"), "Z": ("Z", "3")}


def design_filter(dt, lowpass_hz, highpass_hz, order):
    nyq = 0.5 / dt
    if highpass_hz and highpass_hz > 0:
        return butter(order, [highpass_hz / nyq, lowpass_hz / nyq], btype="bandpass", output="sos")
    return butter(order, lowpass_hz / nyq, btype="lowpass", output="sos")


def pick_stream(st):
    """One location code with E, N, Z traces (prefer '' then the lowest code); returns {comp: Trace}."""
    by_loc = {}
    for tr in st:
        by_loc.setdefault(tr.stats.location, []).append(tr)
    for loc in sorted(by_loc, key=lambda s: (s != "", s)):
        trs = by_loc[loc]
        out = {}
        for comp, suffixes in COMP_SUFFIX.items():
            cand = [t for t in trs if t.stats.channel[-1] in suffixes]
            if cand:
                out[comp] = cand[0]
        if len(out) == 3:
            if any(out[c].stats.channel[-1] in "123" for c in out):
                raise ValueError(f"channels {sorted(t.stats.channel for t in trs)} need an azimuth rotation (not implemented)")
            return out
    raise ValueError(f"no complete E/N/Z triplet in {sorted(t.id for t in st)}")


def process_trace(tr, sens, origin, args, dt, n_points, window_s):
    """Return dict(ok, v, qc...) for one trace. sens = counts per m/s^2 (None for CE: data already in m/s^2)."""
    if tr.stats.npts < 10:
        return {"ok": False, "reason": "empty trace"}
    dt_in = float(tr.stats.delta)
    t_rel = (tr.stats.starttime - origin) + np.arange(tr.stats.npts) * dt_in
    data = tr.data.astype(np.float64)
    counts_absmax = float(np.max(np.abs(data))) if sens else float("nan")
    acc = data / sens if sens else data
    t_start, t_end = float(t_rel[0]), float(t_rel[-1])
    pre = (t_rel >= -args.pre_s) & (t_rel <= -args.pre_gap_s)
    pre_len = float(pre.sum()) * dt_in
    acc_mean = 0.0
    if pre_len >= args.min_pre_s:
        acc_mean = float(acc[pre].mean())
        acc = acc - acc_mean
    vel = cumulative_trapezoid(acc, dx=dt_in, initial=0.0)
    slope = 0.0
    if pre_len >= args.min_pre_s:
        p = np.polyfit(t_rel[pre], vel[pre], 1)
        vel = vel - np.polyval(p, t_rel)
        slope = float(p[0])
    elif pre.sum() > 2:
        vel = vel - vel[pre].mean()
    # taper the ends that lie inside the output window (a record ending during the shaking would leave a step)
    if t_end < window_s and args.taper_s > 0:
        n_tap = min(int(round(args.taper_s / dt_in)), vel.size // 2)
        if n_tap > 1:
            vel[-n_tap:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, n_tap)))
    if t_start > -args.pre_gap_s and args.taper_s > 0:
        n_tap = min(int(round(args.taper_s / dt_in)), vel.size // 2)
        if n_tap > 1:
            vel[:n_tap] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_tap)))
    # anti-alias + resample to dt, cubic interpolation onto the kernel grid, zeros outside the record
    frac = Fraction(dt_in / dt).limit_denominator(1000)
    up, down = frac.numerator, frac.denominator
    if abs(float(frac) - dt_in / dt) > 1e-9:
        raise ValueError(f"{tr.id}: dt_in {dt_in} cannot be resampled to {dt} with a small rational ratio")
    vel_rs = resample_poly(vel, up, down) if (up, down) != (1, 1) else vel.copy()
    t_rs = t_start + np.arange(vel_rs.size) * dt
    spl = CubicSpline(t_rs, vel_rs)
    t_out = np.arange(n_points) * dt
    v_out = np.zeros(n_points)
    inside = (t_out >= t_rs[0]) & (t_out <= t_rs[-1])
    v_out[inside] = spl(t_out[inside])
    t_pre = np.arange(max(-args.pre_s, t_rs[0]), -args.pre_gap_s, dt)
    v_pre = spl(t_pre) if t_pre.size > 2 else np.zeros(0)
    inwin = (t_rel >= 0) & (t_rel <= window_s)
    return {"ok": True, "v": v_out, "v_pre": v_pre, "t_start": t_start, "t_end": t_end, "pre_len_s": pre_len,
            "pga_mps2": float(np.max(np.abs(acc[inwin]))) if inwin.any() else float("nan"),
            "acc_pre_mean_mps2": acc_mean, "counts_absmax": counts_absmax, "baseline_slope_mps2": slope,
            "sps_in": 1.0 / dt_in, "sens": sens if sens else float("nan"),
            "channel": tr.id}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--event", required=True, help="ci38457511 (M7.1) or ci38443183 (M6.4)")
    ap.add_argument("--origin", required=True, help="origin time UTC = t of the kernels' time zero")
    ap.add_argument("--manifest", required=True, help="kernel_manifest.json (station_order, component_order, dt_s, n_points)")
    ap.add_argument("--data-dir", default=None, help="default Station_data/<event>")
    ap.add_argument("--stations-csv", default=str(ROOT / "hercules_gf" / "build" / "stations.csv"), help="lat/lon per station (figure)")
    ap.add_argument("--hypocentre", default="35.7695,-117.5993", help="lat,lon for the distance ordering of the figure")
    ap.add_argument("--pre-s", type=float, default=60.0)
    ap.add_argument("--pre-gap-s", type=float, default=1.0, help="pre-event window ends this long before the origin [s]")
    ap.add_argument("--min-pre-s", type=float, default=3.0, help="shortest pre-event window for mean/trend removal and for 'used'")
    ap.add_argument("--taper-s", type=float, default=3.0)
    ap.add_argument("--lowpass", type=float, default=1.0)
    ap.add_argument("--highpass", type=float, default=0.05)
    ap.add_argument("--filter-order", type=int, default=4)
    ap.add_argument("--exclude", default="", help="comma-separated station names (NET.STA) to exclude")
    ap.add_argument("--exclude-nets", default="", help="comma-separated networks to exclude from 'used' (e.g. CE: records band-passed at 0.07 Hz and short)")
    ap.add_argument("--clip-counts", type=float, default=0.9 * 2 ** 23, help="flag |counts| above this (24-bit full scale)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    man = json.loads(Path(args.manifest).read_text())
    stations = list(man["station_order"])
    comps = list(man["component_order"])
    dt, n_points = float(man["dt_s"]), int(man["n_points"])
    window_s = n_points * dt
    origin = UTCDateTime(args.origin)
    data_dir = Path(args.data_dir) if args.data_dir else ROOT / "Station_data" / args.event
    inv = read_inventory(str(data_dir / "inventory.xml"))
    coords = {}
    with open(args.stations_csv) as fh:
        for r in csv.DictReader(fh):
            coords[r["name"]] = (float(r["lat"]), float(r["lon"]))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    extra_excl = {s for s in args.exclude.split(",") if s}
    excl_nets = {s for s in args.exclude_nets.split(",") if s}

    sos = design_filter(dt, args.lowpass, args.highpass, args.filter_order)
    V_raw = np.zeros((len(stations), len(comps), n_points))
    V_bp = np.zeros_like(V_raw)
    used = np.zeros(len(stations), dtype=bool)
    qc_rows, excluded = [], []
    for i, st_name in enumerate(stations):
        net = st_name.split(".")[0]
        res, reasons = {}, []
        fn = data_dir / "mseed" / f"{st_name}.mseed"
        row = {"station": st_name, "net": net, "lat": coords.get(st_name, (None, None))[0], "lon": coords.get(st_name, (None, None))[1]}
        if not fn.exists():
            reasons.append("no mseed file")
        else:
            try:
                st = read(str(fn))
                st.merge(method=1, fill_value="interpolate")
                trs = pick_stream(st)
            except Exception as e:
                trs = {}
                reasons.append(f"read: {e}")
            for c in comps:
                if c not in trs:
                    continue
                tr = trs[c]
                sens = None
                if net != "CE":
                    try:
                        resp = inv.get_response(tr.id, tr.stats.starttime)
                        sens = float(resp.instrument_sensitivity.value)
                        units = resp.instrument_sensitivity.input_units.upper()
                        if "S**2" not in units and "S^2" not in units:
                            reasons.append(f"{c}: response input units {units} are not acceleration")
                            continue
                    except Exception as e:
                        reasons.append(f"{c}: no response ({str(e)[:60]})")
                        continue
                try:
                    r = process_trace(tr, sens, origin, args, dt, n_points, window_s)
                except Exception as e:
                    reasons.append(f"{c}: {e}")
                    continue
                if not r["ok"]:
                    reasons.append(f"{c}: {r['reason']}")
                    continue
                res[c] = r
        complete = len(res) == len(comps)
        covers = complete and all(res[c]["t_start"] <= -args.min_pre_s and res[c]["t_end"] >= window_s for c in comps)
        if complete and not covers:
            reasons.append("record does not cover [-%.0f, %.0f] s (%.0f..%.0f s)" % (args.min_pre_s, window_s, min(res[c]["t_start"] for c in comps), max(res[c]["t_end"] for c in comps)))
        if st_name in extra_excl:
            reasons.append("excluded by request")
        if net in excl_nets:
            reasons.append(f"network {net} excluded")
        clipped = complete and any(res[c]["counts_absmax"] > args.clip_counts for c in comps if np.isfinite(res[c]["counts_absmax"]))
        if clipped:
            reasons.append("possible clipping (counts near full scale)")
        ok = covers and st_name not in extra_excl and net not in excl_nets and not clipped
        row.update({"used": int(ok), "complete": int(complete), "covers_window": int(covers), "reason": " | ".join(reasons)})
        if complete:
            row.update({"t_start_s": min(res[c]["t_start"] for c in comps), "t_end_s": max(res[c]["t_end"] for c in comps),
                        "pre_len_s": min(res[c]["pre_len_s"] for c in comps), "sps_in": res[comps[0]]["sps_in"],
                        "sens_counts_per_mps2": res[comps[0]]["sens"], "channel_ids": " ".join(res[c]["channel"] for c in comps)})
            for j, c in enumerate(comps):
                V_raw[i, j] = res[c]["v"]
                V_bp[i, j] = sosfiltfilt(sos, res[c]["v"])
                row[f"pga_{c}_mps2"] = res[c]["pga_mps2"]
                row[f"pgv_raw_{c}_mps"] = float(np.max(np.abs(res[c]["v"])))
                row[f"pgv_bp_{c}_mps"] = float(np.max(np.abs(V_bp[i, j])))
                if res[c]["v_pre"].size > int(10.0 / dt):
                    noise = sosfiltfilt(sos, np.concatenate([res[c]["v_pre"], res[c]["v"]]))[: res[c]["v_pre"].size]
                    row[f"noise_bp_{c}_mps"] = float(np.sqrt(np.mean(noise ** 2)))
                    row[f"snr_bp_{c}"] = row[f"pgv_bp_{c}_mps"] / max(row[f"noise_bp_{c}_mps"], 1e-12)
                else:
                    row[f"noise_bp_{c}_mps"] = float("nan")
                    row[f"snr_bp_{c}"] = float("nan")
                row[f"counts_absmax_{c}"] = res[c]["counts_absmax"]
                row[f"baseline_slope_{c}_mps2"] = res[c]["baseline_slope_mps2"]
        if ok:
            used[i] = True
        else:
            excluded.append(st_name)
        qc_rows.append(row)
        extra = ""
        if complete:
            extra = (f"  PGA {max(row[f'pga_{c}_mps2'] for c in comps):.3f} m/s2, PGV(bp) {max(row[f'pgv_bp_{c}_mps'] for c in comps):.4f} m/s, "
                     f"min SNR {min(row[f'snr_bp_{c}'] for c in comps):.0f}, record {row['t_start_s']:.0f}..{row['t_end_s']:.0f} s")
        print(f"{st_name:10s}: {'used' if ok else 'EXCLUDED'} {row['reason']}{extra}")

    n_tr = len(stations) * len(comps)
    np.savetxt(out / "obs_velocity_raw.txt", V_raw.reshape(n_tr * n_points), fmt="%.9e")
    tag = f"bp{args.highpass:g}-{args.lowpass:g}Hz" if args.highpass > 0 else f"lp{args.lowpass:g}Hz"
    np.savetxt(out / f"obs_velocity_{tag}.txt", V_bp.reshape(n_tr * n_points), fmt="%.9e")
    np.savez(out / "obs_velocity.npz", v_raw=V_raw.astype(np.float32), v_bp=V_bp.astype(np.float32),
             stations=np.array(stations), components=np.array(comps), used=used, dt=dt, origin=args.origin, filter=tag)
    (out / "excluded_stations.txt").write_text("\n".join(excluded) + ("\n" if excluded else ""))
    (out / "stations_used.txt").write_text("\n".join(s for s, u in zip(stations, used) if u) + "\n")
    keys = sorted({k for r in qc_rows for k in r}, key=lambda k: (k not in ("station", "net", "used", "complete", "covers_window", "reason", "lat", "lon"), k))
    with open(out / "processing_qc.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(qc_rows)
    prov = {"event": args.event, "origin_utc": args.origin, "dt_s": dt, "n_points": n_points, "window_s": window_s,
            "pre_event_window_s": [-args.pre_s, -args.pre_gap_s], "min_pre_s": args.min_pre_s, "taper_s": args.taper_s,
            "filter": {"type": "butterworth sos, sosfiltfilt (zero phase)", "order": args.filter_order, "lowpass_hz": args.lowpass, "highpass_hz": args.highpass},
            "response": "FDSN: counts / StationXML instrument sensitivity (flat accelerometers); CE: CSMIP V2 corrected acceleration (CGS band-pass 0.07-40 Hz)",
            "stations_total": len(stations), "stations_used": int(used.sum()), "excluded": excluded, "excluded_nets": sorted(excl_nets),
            "trace_order": "station (kernel_manifest station_order) x component (E,N,Z up) x time; excluded stations keep their traces (zero where no record)",
            "units": "m/s", "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "processing_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(f"\n{used.sum()} of {len(stations)} stations used; excluded: {' '.join(excluded) or 'none'}")
    print(f"wrote {out / 'obs_velocity_raw.txt'} ({n_tr * n_points} values), obs_velocity_{tag}.txt, obs_velocity.npz, processing_qc.csv, excluded_stations.txt, stations_used.txt")

    if not args.no_figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        hyp = tuple(float(v) for v in args.hypocentre.split(","))
        dist = np.array([np.hypot((r["lat"] - hyp[0]) * 111.0, (r["lon"] - hyp[1]) * 111.0 * np.cos(np.radians(hyp[0])))
                         if r["lat"] is not None else np.nan for r in qc_rows])
        order = np.argsort(dist)
        t = np.arange(n_points) * dt
        fig, axes = plt.subplots(1, len(comps), figsize=(6 * len(comps), 0.28 * len(stations) + 2), sharey=True)
        for j, c in enumerate(comps):
            ax = axes[j]
            for k, i in enumerate(order):
                v = V_bp[i, j]
                if np.abs(v).max() <= 0:
                    ax.text(1.0, k, f"{stations[i]} no data", fontsize=6, color="0.5", va="center")
                    continue
                ax.plot(t, k + 0.45 * v / max(np.abs(v).max(), 1e-12), lw=0.5, color="k" if used[i] else "0.6")
                ax.text(-1.0, k, f"{stations[i]} {dist[i]:.0f}km {np.abs(v).max() * 100:.1f}{'' if used[i] else ' (excl)'}", fontsize=6, ha="right", va="center")
            ax.set_title(f"{args.event} {c} velocity, {tag}, normalised per trace (label: cm/s; grey = excluded)")
            ax.set_xlabel("time after origin [s]")
            ax.set_xlim(-20, window_s)
            ax.set_yticks([])
        axes[0].set_ylabel("stations by epicentral distance")
        fig.tight_layout()
        fig.savefig(out / "record_section.png", dpi=130)
        print(f"wrote {out / 'record_section.png'}")


if __name__ == "__main__":
    main()
