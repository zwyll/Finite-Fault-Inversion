#!/usr/bin/env python
"""
End-to-end check of the Ridgecrest 2019 inversion inputs: push a model (--model, inversion output format)
(fault_model.txt: slip, rake, rise/fall times, rupture times) through the inversion code's own
forward operator (sa_inversion_heatbath_GPU_MPI_v2.py: station selection, band-pass, STF, rake mixing,
rupture-time shifts) and compare the synthetic velocities with the processed TSMIP records.

Reports per station: variance reduction, max normalised cross-correlation and its lag (+ = synthetic EARLY, − = synthetic
late), amplitude ratio; writes forward_check_usgs.json / .csv and forward_check_usgs.png.
Run from the inversion directory (inputs are read by their relative names, like the inversion):
  ~/venvs/ffi/bin/python forward_check.py [--max-lag-s 4] [--no-figure]
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(1, os.environ.get("FFI_ENGINE_DIR") or os.path.abspath(os.path.join(HERE, "..", "..", "..")))  # the engine: next to this script,
# in $FFI_ENGINE_DIR, or at the root of the repository when the script runs in place
import sa_inversion_heatbath_GPU_MPI_v2 as sa  # noqa: E402


def xcorr_lag(o, s, max_lag):
    """Max normalised cross-correlation of o and s for |lag| <= max_lag samples; lag > 0 = s is EARLY (o(t+lag) matches s(t)), lag < 0 = s is late."""
    no, ns = np.linalg.norm(o), np.linalg.norm(s)
    if no == 0 or ns == 0:
        return 0.0, 0
    best, best_lag = -2.0, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            c = np.dot(o[lag:], s[: o.size - lag])
        else:
            c = np.dot(o[: o.size + lag], s[-lag:])
        c /= no * ns
        if c > best:
            best, best_lag = c, lag
    return float(best), int(best_lag)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-lag-s", type=float, default=4.0)
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--tag", default="usgs")
    ap.add_argument("--model", default=None, help="inversion output model (lat lon depth slip_cm rake strike dip t_rup t1 t2) instead of the USGS model")
    ap.add_argument("--lowpass", type=float, default=None, help="override LOWPASS_CUTOFF_HZ")
    ap.add_argument("--highpass", type=float, default=None, help="override HIGHPASS_CUTOFF_HZ (0 = low-pass only)")
    args = ap.parse_args()
    if args.lowpass is not None:
        sa.LOWPASS_CUTOFF_HZ = args.lowpass
    if args.highpass is not None:
        sa.HIGHPASS_CUTOFF_HZ = args.highpass or None

    t0 = time.time()
    print("loading G ...", flush=True)
    G = np.load(sa.GREEN_FUNCTIONS_FILE)
    d = np.loadtxt(sa.OBSERVED_VELOCITY_FILE)
    dist = np.loadtxt(sa.SUBFAULT_DISTANCES_FILE, skiprows=2).reshape(-1)
    with open(sa.STATION_ORDER_FILE) as fh:
        man = json.load(fh)
    order = man["station_order"]
    with open(sa.EXCLUDED_STATIONS_FILE) as fh:
        excl = {ln.strip() for ln in fh if ln.strip()}
    G, d = sa._apply_station_selection(G, d)
    sa._load_mu_area()
    stations = [s for s in order if s not in excl]
    n_sta, n_comp, n_pts = sa.N_STATIONS, sa.N_COMPONENTS, sa.N_POINTS
    assert len(stations) == n_sta and G.shape == (n_sta * n_comp * n_pts, 2 * sa.N_SUBFAULTS), (G.shape, n_sta)
    print(f"  {n_sta} stations, G {G.shape}, loaded in {time.time() - t0:.0f} s", flush=True)

    print("band-pass filtering G and d ...", flush=True)
    G = sa.prefilter_green_functions(G)
    d = sa.apply_filter_if_needed(d)

    # USGS model -> parameter vector [slip, rake, T1, T2] x N + [v_rup] x N
    if args.model:
        fm = np.loadtxt(args.model)
        assert fm.shape[0] == sa.N_SUBFAULTS
        slip, rake, t_rup, t_rise, t_fall = fm[:, 3] / 100.0, fm[:, 4], fm[:, 7], fm[:, 8], fm[:, 9]
        print(f"model from {args.model}")
    else:
        fm = np.loadtxt(sa.FAULT_GEOMETRY_FILE, skiprows=14)
        assert fm.shape[0] == sa.N_SUBFAULTS
        slip, rake, t_rup, t_rise, t_fall = fm[:, 6], fm[:, 7], fm[:, 8], fm[:, 9], fm[:, 10]
    N = sa.N_SUBFAULTS
    x = np.zeros(5 * N)
    x[0:4 * N:4], x[1:4 * N:4], x[2:4 * N:4], x[3:4 * N:4] = slip, rake, t_rise, t_fall
    v = np.where(t_rup > 1e-3, dist / np.maximum(t_rup, 1e-3), 3000.0)
    v[dist <= 0] = 3000.0
    x[4 * N:] = v
    M0, _ = sa._compute_moment_from_slip(slip)
    print(f"model: total slip {slip.sum():.1f} m, max {slip.max():.2f} m, M0 (mu_area) {M0:.3e} N m "
          f"(target {sa.MOMENT_TARGET:.2e}), v_rup {v[dist > 0].min() / 1e3:.2f}-{v[dist > 0].max() / 1e3:.2f} km/s", flush=True)

    print(f"forward modelling {sa.N_SUBFAULTS} patches on the CPU ...", flush=True)
    t1 = time.time()
    contribs = sa.compute_per_subfault_contribs(x, G, subfault_distances=dist)
    syn = np.sum(contribs, axis=0)
    print(f"  done in {time.time() - t1:.0f} s", flush=True)

    # misfit as the code computes it (per-station RMS normalisation)
    trace_rms = np.zeros(n_sta * n_comp)
    for i in range(n_sta):
        rms = [max(float(np.sqrt(np.mean(d[(i * n_comp + j) * n_pts:(i * n_comp + j + 1) * n_pts] ** 2))), 1e-10) for j in range(n_comp)]
        trace_rms[i * n_comp:(i + 1) * n_comp] = max(rms)
    misfit = sa.compute_waveform_misfit(d, syn, trace_rms)
    zero_misfit = sa.compute_waveform_misfit(d, np.zeros_like(d), trace_rms)
    misfit = misfit[0] if isinstance(misfit, tuple) else misfit
    zero_misfit = zero_misfit[0] if isinstance(zero_misfit, tuple) else zero_misfit
    print(f"code misfit: USGS model {misfit:.4f}, zero model {zero_misfit:.4f}  (normalised SSR, lower is better)")

    D = d.reshape(n_sta, n_comp, n_pts)
    S = syn.reshape(n_sta, n_comp, n_pts)
    max_lag = int(round(args.max_lag_s / sa.DT))
    rows = []
    for i, st in enumerate(stations):
        vr = 1.0 - np.sum((D[i] - S[i]) ** 2) / max(np.sum(D[i] ** 2), 1e-30)
        row = {"station": st, "vr": float(vr), "amp_ratio": float(np.sqrt(np.sum(S[i] ** 2) / max(np.sum(D[i] ** 2), 1e-30))),
               "pgv_obs_mps": float(np.abs(D[i]).max()), "pgv_syn_mps": float(np.abs(S[i]).max())}
        for j, c in enumerate(man["component_order"]):
            cc, lag = xcorr_lag(D[i, j], S[i, j], max_lag)
            row[f"cc_{c}"], row[f"lag_{c}_s"] = cc, lag * sa.DT
            row[f"vr_{c}"] = float(1.0 - np.sum((D[i, j] - S[i, j]) ** 2) / max(np.sum(D[i, j] ** 2), 1e-30))
        rows.append(row)
    vr_all = 1.0 - np.sum((D - S) ** 2) / np.sum(D ** 2)
    lags = np.array([[r[f"lag_{c}_s"] for c in man["component_order"]] for r in rows])
    ccs = np.array([[r[f"cc_{c}"] for c in man["component_order"]] for r in rows])
    summary = {"tag": args.tag, "n_stations": n_sta, "filter_hz": [sa.HIGHPASS_CUTOFF_HZ, sa.LOWPASS_CUTOFF_HZ],
               "vr_total": float(vr_all), "vr_station_median": float(np.median([r["vr"] for r in rows])),
               "cc_median": float(np.median(ccs)), "lag_median_s": float(np.median(lags)),
               "lag_mean_s": float(np.mean(lags)), "amp_ratio_median": float(np.median([r["amp_ratio"] for r in rows])),
               "code_misfit_usgs": float(misfit), "code_misfit_zero": float(zero_misfit), "M0_usgs_Nm": float(M0)}
    print(json.dumps(summary, indent=1))
    print(f"{'station':8s} {'VR':>6s} {'amp':>5s} {'ccE':>5s} {'ccN':>5s} {'ccZ':>5s} {'lagE':>5s} {'lagN':>5s} {'lagZ':>5s} {'pgv_obs':>8s} {'pgv_syn':>8s}")
    for r in rows:
        print(f"{r['station']:8s} {r['vr']:6.2f} {r['amp_ratio']:5.2f} {r['cc_E']:5.2f} {r['cc_N']:5.2f} {r['cc_Z']:5.2f} "
              f"{r['lag_E_s']:5.1f} {r['lag_N_s']:5.1f} {r['lag_Z_s']:5.1f} {r['pgv_obs_mps']:8.4f} {r['pgv_syn_mps']:8.4f}")
    with open(f"forward_check_{args.tag}.json", "w") as fh:
        json.dump({"summary": summary, "stations": rows}, fh, indent=1)
    with open(f"forward_check_{args.tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez(f"forward_check_{args.tag}_traces.npz", obs=D.astype(np.float32), syn=S.astype(np.float32),
             stations=np.array(stations), dt=sa.DT)

    if not args.no_figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # order by epicentral distance from the response coordinates in processing_qc.csv if present
        qc = {}
        if os.path.exists(os.path.join("observed", "processing_qc.csv")):
            with open(os.path.join("observed", "processing_qc.csv")) as fh:
                for r in csv.DictReader(fh):
                    qc[r["station"]] = r
        hyp = tuple(float(v) for v in os.environ.get("FC_HYPOCENTRE", "35.7695,-117.5993").split(","))  # lat,lon; set FC_HYPOCENTRE for the M6.4

        def dist_km(st):
            r = qc.get(st)
            if not r or not r.get("lat"):
                return 1e9
            return float(np.hypot((float(r["lat"]) - hyp[0]) * 111.0, (float(r["lon"]) - hyp[1]) * 111.0 * np.cos(np.radians(hyp[0]))))

        idx = sorted(range(n_sta), key=lambda i: dist_km(stations[i]))
        t = np.arange(n_pts) * sa.DT
        fig, axes = plt.subplots(1, n_comp, figsize=(6.5 * n_comp, 0.3 * n_sta + 2), sharey=True)
        for j, c in enumerate(man["component_order"]):
            ax = axes[j]
            for k, i in enumerate(idx):
                sc = max(np.abs(D[i, j]).max(), 1e-12)
                ax.plot(t, k + 0.45 * D[i, j] / sc, lw=0.5, color="k")
                ax.plot(t, k + 0.45 * S[i, j] / sc, lw=0.5, color="r", alpha=0.8)
                ax.text(-1, k, f"{stations[i]} {dist_km(stations[i]):.0f}km VR{rows[i][f'vr_{c}']:.2f} cc{rows[i][f'cc_{c}']:.2f}",
                        fontsize=6, ha="right", va="center")
            ax.set_title(f"{c}: observed (black) vs synthetic (red), {args.tag}, {sa.HIGHPASS_CUTOFF_HZ}-{sa.LOWPASS_CUTOFF_HZ} Hz, per-trace scale = obs max")
            ax.set_xlabel("time after origin [s]")
            ax.set_xlim(-22, n_pts * sa.DT)
            ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(f"forward_check_{args.tag}.png", dpi=130)
        print(f"wrote forward_check_{args.tag}.png")
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
