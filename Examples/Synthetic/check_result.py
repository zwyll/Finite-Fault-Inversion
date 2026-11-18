#!/usr/bin/env python
"""
Check the result of the synthetic test case against the rupture it was made from.

Run it in the run directory after the inversion (see make_synthetic_case.py):
    python <repository>/Examples/Synthetic/check_result.py [--model synthetic_model.txt]

It compares the recovered model (output of the engine: lat lon depth slip_cm rake strike dip t_rup t1 t2) with the
true rupture stored in fault_model.txt, computes the fit of the records and of the static offsets with the forward
model of the engine, prints the two slip distributions on the patch grid, and ends with PASS or FAIL.

Limits of the test (they hold with room for the four random seeds tried, RNG_SEED 1 to 4):
    slip correlation >= 0.80, moment within 10 %, peak slip within 35 %, mean rake within 5 deg,
    rupture-time error (rms over patches above 25 % of the peak slip) <= 0.5 s,
    variance reduction of the records >= 0.90, variance reduction of the static offsets >= 0.98.
The mean rake is the direction of the summed slip vector. The rake of single patches is printed for information
only: the objective does not smooth rake, neighbouring patches trade off, and single patches scatter by 15 to 20
degrees around the truth in this case while their mean is recovered.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("FFI_ENGINE_DIR") or os.path.abspath(os.path.join(HERE, "..", "..")))

LIMITS = {"slip_corr": 0.80, "moment_err": 0.10, "peak_err": 0.35, "mean_rake_err_deg": 5.0, "t_rup_err_s": 0.5,
          "wave_vr": 0.90, "gnss_vr": 0.98}


def mean_rake(slip, rake_deg):
    """Direction (deg) of the summed slip vector."""
    lam = np.radians(rake_deg)
    return float(np.degrees(np.arctan2(np.sum(slip * np.sin(lam)), np.sum(slip * np.cos(lam)))))


def grid_text(v, nx, ny, fmt="{:5.2f}"):
    return "\n".join("    " + " ".join(fmt.format(v[iy * nx + ix]) for ix in range(nx)) for iy in range(ny))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="model file of the engine (default: <CHECKPOINT_BASENAME>.txt of run_config.json)")
    args = ap.parse_args()
    if not os.path.exists("kernel_manifest.json"):
        raise SystemExit("run this script in the run directory of the synthetic case")
    import sa_inversion_heatbath_GPU_MPI_v2 as sa
    n = sa.N_SUBFAULTS
    nx, ny = sa.GRID_NX, sa.GRID_NY
    model_file = args.model or f"{sa.CHECKPOINT_BASENAME}.txt"
    if not os.path.exists(model_file):
        raise SystemExit(f"{model_file} not found: run the engine in this directory first")

    truth = np.loadtxt(sa.FAULT_GEOMETRY_FILE, skiprows=14)
    slip_t, rake_t, trup_t = truth[:, 6], truth[:, 7], truth[:, 8]
    res = np.loadtxt(model_file)
    assert res.shape[0] == n, (res.shape, n)
    slip_r, rake_r, trup_r, t1_r, t2_r = res[:, 3] / 100.0, res[:, 4], res[:, 7], res[:, 8], res[:, 9]

    sa._load_mu_area()
    m0_t, _ = sa._compute_moment_from_slip(slip_t)
    m0_r, _ = sa._compute_moment_from_slip(slip_r)
    big = slip_t >= 0.25 * slip_t.max()
    out = {
        "slip_corr": float(np.corrcoef(slip_t, slip_r)[0, 1]),
        "moment_err": abs(m0_r / m0_t - 1.0),
        "peak_err": abs(slip_r.max() / slip_t.max() - 1.0),
        "mean_rake_err_deg": abs(mean_rake(slip_r, rake_r) - mean_rake(slip_t, rake_t)),
        "patch_rake_err_deg": float(np.sum(slip_t * np.abs(rake_r - rake_t)) / np.sum(slip_t)),
        "t_rup_err_s": float(np.sqrt(np.mean((trup_r[big] - trup_t[big]) ** 2))),
    }

    # fit of the records and of the static offsets, with the forward model and the filter of the engine
    G = sa.prefilter_green_functions(np.load(sa.GREEN_FUNCTIONS_FILE))
    d = sa.apply_filter_if_needed(np.loadtxt(sa.OBSERVED_VELOCITY_FILE))
    dist = np.loadtxt(sa.SUBFAULT_DISTANCES_FILE, skiprows=2).reshape(-1)
    x = np.zeros(5 * n)
    x[0:4 * n:4], x[1:4 * n:4], x[2:4 * n:4], x[3:4 * n:4] = slip_r, rake_r, t1_r, t2_r
    x[4 * n:] = np.where(trup_r > 1e-6, dist / np.maximum(trup_r, 1e-6), sa.INITIAL_VRUP_MPS)
    syn = np.sum(sa.compute_per_subfault_contribs(x, G, subfault_distances=dist), axis=0)
    out["wave_vr"] = 1.0 - float(np.sum((d - syn) ** 2) / np.sum(d ** 2))
    D = d.reshape(-1, sa.N_POINTS); S = syn.reshape(-1, sa.N_POINTS)
    cc = [float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30)) for a, b in zip(D, S)]
    sg = sa.load_static_gnss(sa.STATIC_GNSS_DATA_FILE, sa.STATIC_GNSS_GF_FILE)
    out["gnss_vr"] = sa.static_gnss_variance_reduction(sa.static_gnss_forward(x, sg), sg)

    print(f"\nsynthetic test: {model_file} against the true rupture of {sa.FAULT_GEOMETRY_FILE}")
    print(f"  true slip (m), {nx} patches along strike x {ny} down dip:\n{grid_text(slip_t, nx, ny)}")
    print(f"  recovered slip (m):\n{grid_text(slip_r, nx, ny)}")
    mw = lambda m: (np.log10(m) - 9.1) / 1.5
    print(f"  moment: true {m0_t:.3e} N m (Mw {mw(m0_t):.2f}), recovered {m0_r:.3e} N m (Mw {mw(m0_r):.2f})")
    print(f"  peak slip: true {slip_t.max():.2f} m, recovered {slip_r.max():.2f} m")
    print(f"  mean rake: true {mean_rake(slip_t, rake_t):.1f} deg, recovered {mean_rake(slip_r, rake_r):.1f} deg; "
          f"single patches differ from the truth by {out['patch_rake_err_deg']:.1f} deg (slip-weighted mean, for information)")
    print(f"  median zero-lag correlation of the {len(cc)} traces: {np.median(cc):.3f}")
    rows = [("slip_corr", "slip correlation", ">=", "{:.3f}"), ("moment_err", "moment error", "<=", "{:.1%}"),
            ("peak_err", "peak-slip error", "<=", "{:.1%}"), ("mean_rake_err_deg", "mean-rake error (deg)", "<=", "{:.1f}"),
            ("t_rup_err_s", "rupture-time error, rms (s)", "<=", "{:.2f}"), ("wave_vr", "variance reduction, records", ">=", "{:.3f}"),
            ("gnss_vr", "variance reduction, static offsets", ">=", "{:.3f}")]
    ok_all = True
    print(f"\n  {'measure':36s} {'value':>8s}   limit   result")
    for key, name, sense, fmt in rows:
        ok = out[key] >= LIMITS[key] if sense == ">=" else out[key] <= LIMITS[key]
        ok_all &= bool(ok)
        print(f"  {name:36s} {fmt.format(out[key]):>8s}   {sense} {fmt.format(LIMITS[key]):>6s}  {'ok' if ok else 'NOT MET'}")
    with open(model_file, "rb") as fh:
        md5 = hashlib.md5(fh.read()).hexdigest()
    print(f"\n  md5 of {model_file}: {md5}")
    out.update(model=model_file, md5=md5, passed=bool(ok_all), median_trace_correlation=float(np.median(cc)))
    with open("check_result.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print("\nSYNTHETIC TEST: " + ("PASS" if ok_all else "FAIL"))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
