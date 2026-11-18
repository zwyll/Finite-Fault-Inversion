#!/usr/bin/env python3
"""
Assemble finite-fault Green's functions from Hercules reciprocity runs laid
out by make_reciprocity_cases.py (Hualien 2024: USGS plane + extra planes;
Ridgecrest 2019: planes ellf_nw / ellf_se / sllf in a rotated domain), and
validate them against the SRFH validation run.

    assemble_gf.py --root /scratch/.../recip_runs --plane ellf_se   # build kernels_ellf_se/
    assemble_gf.py --root /scratch/.../recip_runs --validate        # compare with validation_srfh_*

Station names may contain dots (CI.CLC); case directories are <name>_<X|Y|Z>.
The hypocentre cell of a plane may lie outside the plane (Ridgecrest ellf_nw:
cell 10 of 9 is the M7.1 hypocentre cell shared with ellf_se); the distance
table is then measured from the extrapolated cell centre.

Physics (Hercules doc/reciprocity_workflow.md).  Run (station m, force
direction k) records at every patch n the tensor strain eps6 = (XX, YY, ZZ,
XY, YZ, XZ) due to a force F0*g(t) along solver axis k (X north, Y east,
Z down).  By reciprocity the displacement component k at station m caused by
a 1 m slip ramp g(t) on patch n with orientation (strike_eff, dip, rake) is

    u_k(m, n, t) = (mu_n * A_n / F0) * sum_ij v_ij(strike_eff, dip, rake) * eps_ij^(m,k)(n, t)

with v = n t^T + t n^T (double-couple orientation tensor) and the UTM
grid-convergence angle added to the geographic strike exactly as Hercules
does.  g(t) is the held linear ramp over ONE output interval (0.015 s), so
for an arbitrary slip history D(t) sampled at that interval

    u(t_i) = sum_j [D(t_{j+1}) - D(t_j)] * u_ramp(t_{i-j})          (exact for piecewise-linear D)
    v(t_i) = sum_j  dD_j * d/dt u_ramp(t_{i-j})

The inversion code (sa_inversion_heatbath_GPU_MPI_v2.py) computes
    v_syn = IFFT( FFT(G) * FFT(slip_rate) )            (no dt factor)
with slip_rate sampled at DT, so the matrix column written here is
    G = dt * d/dt u_ramp   (central differences; dimensionless),
for a pure strike-slip (rake 0, column 2n) and pure dip-slip (rake 90,
column 2n+1) unit mechanism on every USGS patch n (0-based USGS order, 225
columns pairs; patches without a receiver get zero columns), rows ordered
(station, component, time) with the component order given by --components
(default E, N, Up in TRUE geographic directions: the solver's grid-north
frame is rotated by the station's convergence angle).  mu_n is rho*Vs^2 of
the receiver's element from station_mediums.txt.

Requires numpy; pandas speeds up the ASCII reads; scipy adds a 1 Hz
low-pass to the validation report.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

STRAIN_COLS = ("Eps_XX", "Eps_YY", "Eps_ZZ", "Eps_XY", "Eps_YZ", "Eps_XZ")
DISP_COLS = ("X|(m)", "Y-(m)", "Z.(m)")
VEL_COLS = ("X|(m/s)", "Y-(m/s)", "Z.(m/s)")


# ----------------------------------------------------------------------------
def v6_from_sdr(strike_deg, dip_deg, rake_deg):
    """Double-couple orientation tensor packed as (XX,YY,ZZ,2XY,2YZ,2XZ) in the
    solver frame (x north, y east, z down) so that v6 . eps6 = M:eps / M0."""
    s, d, r = np.deg2rad([strike_deg, dip_deg, rake_deg])
    n = np.array([-np.sin(s) * np.sin(d), np.cos(s) * np.sin(d), -np.cos(d)])
    t = np.array([np.cos(r) * np.cos(s) + np.sin(r) * np.sin(s) * np.cos(d),
                  np.cos(r) * np.sin(s) - np.sin(r) * np.cos(s) * np.cos(d),
                  -np.sin(r) * np.sin(d)])
    v = np.outer(n, t) + np.outer(t, n)
    return np.array([v[0, 0], v[1, 1], v[2, 2], 2 * v[0, 1], 2 * v[1, 2], 2 * v[0, 2]])


def read_header(path):
    with open(path) as f:
        return f.readline().lstrip("#").split()


def load_numeric(path):
    try:
        import pandas as pd
        return pd.read_csv(path, sep=r"\s+", comment="#", header=None, dtype=np.float64).to_numpy()
    except ImportError:
        return np.loadtxt(path, comments="#")


def read_station_columns(path, cols):
    names = read_header(path)
    idx = [names.index(c) for c in cols]
    a = load_numeric(path)
    return a[:, 0], a[:, idx].T  # time, (len(cols), T)


def read_mediums(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split()
        out[int(p[0])] = {"medium": p[1], "x": float(p[6]), "y": float(p[7]), "z": float(p[8]),
                          "h": float(p[12]), "vp": float(p[13]), "vs": float(p[14]), "rho": float(p[15])}
    return out


def load_case_strains(case_dir, n_rec, n_t, cache=True, log=print):
    """Return eps (n_rec, 6, n_t) float64, mu (n_rec,), t (n_t,) for one FORCE case."""
    npz = case_dir / "strain_tensor_cache.npz"
    if cache and npz.exists():
        d = np.load(npz)
        if d["eps"].shape == (n_rec, 6, n_t):
            return d["eps"].astype(np.float64), d["mu"], d["t"]
    t0 = time.time()
    eps = np.zeros((n_rec, 6, n_t))
    tt = None
    for i in range(n_rec):
        t, e = read_station_columns(case_dir / "outputfiles" / "stations" / f"station.{i}", STRAIN_COLS)
        if e.shape[1] < n_t:
            raise SystemExit(f"{case_dir.name}/station.{i}: {e.shape[1]} samples < {n_t}")
        eps[i] = e[:, :n_t]
        tt = t[:n_t] if tt is None else tt
    med = read_mediums(case_dir / "outputfiles" / "stations" / "station_mediums.txt")
    mu = np.array([med[i]["rho"] * med[i]["vs"] ** 2 for i in range(n_rec)])
    if any(med[i]["medium"] != "elastic" for i in range(n_rec)):
        raise SystemExit(f"{case_dir.name}: non-elastic receivers")
    if cache:
        np.savez(npz, eps=eps.astype(np.float32), mu=mu, t=tt)
    log(f"  read {case_dir.name}: {n_rec} receivers x {n_t} samples in {time.time()-t0:.0f} s")
    return eps, mu, tt


def rotation_to_geographic(convergence_deg):
    """Rows: true N, true E, Up as combinations of solver (X north-grid, Y east-grid, Z down).
    convergence = azimuth of true north in the solver frame (clockwise from grid north)."""
    c, s = math.cos(math.radians(convergence_deg)), math.sin(math.radians(convergence_deg))
    return {"N": np.array([c, s, 0.0]), "E": np.array([-s, c, 0.0]), "Z": np.array([0.0, 0.0, -1.0]),
            "U": np.array([0.0, 0.0, -1.0]), "D": np.array([0.0, 0.0, 1.0]),
            "X": np.array([1.0, 0.0, 0.0]), "Y": np.array([0.0, 1.0, 0.0])}


def lowpass(x, dt, f_hz=1.0, order=4):
    try:
        from scipy.signal import butter, sosfiltfilt
    except ImportError:
        return None
    sos = butter(order, f_hz, fs=1.0 / dt, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def rel_l2(a, b):
    den = np.linalg.norm(a)
    return float(np.linalg.norm(a - b) / den) if den > 0 else math.nan


# ----------------------------------------------------------------------------
def load_project(root):
    summary = json.loads((root / "summary.json").read_text())
    receivers = list(csv.DictReader(open(root / "receivers.csv")))
    stations = list(csv.DictReader(open(root / "stations.csv")))
    subfaults = list(csv.DictReader(open(root / "subfaults.csv")))
    return summary, receivers, stations, subfaults


def detect_n_t(root, stations, dirs, n_rec, expected):
    """Common number of samples across all FORCE outputs (first and last receiver per case)."""
    n = expected
    for st in stations:
        for k in dirs:
            for i in (0, n_rec - 1):
                f = root / "cases" / f"{st['name']}_{k}" / "outputfiles" / "stations" / f"station.{i}"
                if not f.exists():
                    raise SystemExit(f"missing {f}")
                with open(f) as fh:
                    rows = sum(1 for line in fh if line.strip() and not line.startswith("#"))
                n = min(n, rows)
    return n


def assemble(args):
    root = Path(args.root).resolve()
    out = Path(args.out) if args.out else root / "kernels"
    out.mkdir(parents=True, exist_ok=True)
    summary, receivers, stations, subfaults = load_project(root)
    kc = summary["kernel_convention"]
    F0 = float(kc["force_amplitude_n"])
    dt = float(summary["time"]["station_dt_s"])
    dirs = summary["force_directions"]
    if dirs != ["X", "Y", "Z"]:
        raise SystemExit("all three force directions are needed to rotate to geographic components")
    n_rec_all = len(receivers)                       # receivers written by every FORCE case (all planes)
    planes_meta = summary.get("planes")
    plane = args.plane
    if planes_meta is None:
        if plane != "usgs":
            raise SystemExit("this project has no extra planes; only --plane usgs is available")
        grid_nx, grid_ny = summary["usgs_model"]["nx"], summary["usgs_model"]["ny"]
        hyp = summary["usgs_model"]["hypocenter"]
    else:
        if plane not in planes_meta:
            raise SystemExit(f"unknown plane {plane}; available: {sorted(planes_meta)}")
        grid_nx, grid_ny = planes_meta[plane]["nx"], planes_meta[plane]["ny"]
        hyp = planes_meta[plane]["hypocenter"]
        if not args.out:
            out = root / f"kernels_{plane}"
            out.mkdir(parents=True, exist_ok=True)
    rec_sel = [r for r in receivers if r.get("plane", "usgs") == plane]
    subfaults = [s_ for s_ in subfaults if s_.get("plane", "usgs") == plane]
    rec_idx = np.array([int(r["receiver_index"]) for r in rec_sel])
    n_rec = len(rec_sel)
    n_sub = grid_nx * grid_ny
    n_t = detect_n_t(root, stations, dirs, n_rec_all, summary["time"]["station_samples_expected"])
    comps = list(args.components.upper())
    M = len(stations)
    print(f"plane {plane}: stations {M}, receivers {n_rec} of {n_sub} patches ({n_rec_all} receivers per case in all), "
          f"samples {n_t} at {dt} s, components {comps}, F0 {F0:.3e} N -> {out}")

    sub_of_rec = np.array([int(r["subfault"]) - 1 for r in rec_sel])
    area = np.array([float(r["area_m2"]) for r in rec_sel])
    strike_eff = np.array([float(r["strike_eff_deg"]) for r in rec_sel])
    dip = np.array([float(r["dip_deg"]) for r in rec_sel])
    v6_ss = np.array([v6_from_sdr(s, d, 0.0) for s, d in zip(strike_eff, dip)])    # (n_rec, 6)
    v6_ds = np.array([v6_from_sdr(s, d, 90.0) for s, d in zip(strike_eff, dip)])

    G = np.zeros((M * len(comps) * n_t, 2 * n_sub))
    U = np.zeros((M, len(comps), n_rec, 2, n_t), dtype=np.float32) if args.save_displacement else None
    mu_ref = None
    for m, st in enumerate(stations):
        print(f"station {st['name']} ({m+1}/{M})")
        R = rotation_to_geographic(float(st["convergence_deg"]))
        u_solver = np.zeros((3, 2, n_rec, n_t))  # (solver axis k, mech, patch, time)
        for ik, k in enumerate(dirs):
            eps, mu, _ = load_case_strains(root / "cases" / f"{st['name']}_{k}", n_rec_all, n_t, cache=not args.no_cache)
            eps, mu = eps[rec_idx], mu[rec_idx]
            if mu_ref is None:
                mu_ref = mu
            elif not np.allclose(mu, mu_ref, rtol=1e-6):
                raise SystemExit(f"{st['name']}_{k}: receiver rigidities differ from the first case")
            scale = mu * area / F0
            u_solver[ik, 0] = np.einsum("nc,nct->nt", v6_ss, eps) * scale[:, None]
            u_solver[ik, 1] = np.einsum("nc,nct->nt", v6_ds, eps) * scale[:, None]
        for ic, c in enumerate(comps):
            u_c = np.einsum("k,kpnt->pnt", R[c], u_solver)        # (mech, patch, time)
            g = np.gradient(u_c, axis=-1)                           # = dt * du/dt
            for mech in range(2):
                rows = slice((m * len(comps) + ic) * n_t, (m * len(comps) + ic + 1) * n_t)
                G[rows, 2 * sub_of_rec + mech] = g[mech].T
                if U is not None:
                    U[m, ic, :, mech] = u_c[mech]

    np.save(out / "green_functions_matrix_1hz.npy", G)
    mu_area = np.zeros(n_sub)
    mu_area[sub_of_rec] = mu_ref * area
    np.save(out / "mu_area.npy", mu_area)
    usable = np.zeros(n_sub, dtype=bool)
    usable[sub_of_rec] = True
    np.save(out / "usable_patch_mask.npy", usable)
    if U is not None:
        np.savez(out / "displacement_ramp_kernels.npz", u=U, dt=dt, stations=[s["name"] for s in stations],
                 components=comps, receiver_subfault_1based=sub_of_rec + 1)
    # distances from the hypocentre cell centre, for the inversion's rupture-time parameterisation.
    # The hypocentre cell may lie outside the plane (hypo_ix/hypo_iy outside 1..nx/1..ny), so its centre is
    # extrapolated from cell (1,1) with the along-strike and down-dip steps of the subfault grid.
    subfaults = sorted(subfaults, key=lambda s_: int(s_["index"]))          # plane order (iy-1)*nx + ix
    def cell_xyz(ix, iy):
        s_ = next(s_ for s_ in subfaults if int(s_["ix"]) == ix and int(s_["iy"]) == iy)
        return np.array([float(s_["x_north_m"]), float(s_["y_east_m"]), float(s_["z_solver_m"])])
    c11 = cell_xyz(1, 1)
    a_vec = (cell_xyz(grid_nx, 1) - c11) / (grid_nx - 1) if grid_nx > 1 else np.zeros(3)
    b_vec = (cell_xyz(1, grid_ny) - c11) / (grid_ny - 1) if grid_ny > 1 else np.zeros(3)
    hix, hiy = int(hyp["cell_ix_1based"]), int(hyp["cell_iy_1based"])
    h_xyz = c11 + (hix - 1) * a_vec + (hiy - 1) * b_vec
    inside = 1 <= hix <= grid_nx and 1 <= hiy <= grid_ny
    dist = [float(np.linalg.norm(np.array([float(s_["x_north_m"]), float(s_["y_east_m"]), float(s_["z_solver_m"])]) - h_xyz))
            for s_ in subfaults]
    (out / "subfault_distances.txt").write_text(
        "# distance [m] from the hypocentre cell centre (plane %s, cell ix %d iy %d, %s the plane; solver x/y/z %.1f %.1f %.1f) "
        "to each subfault centre, plane order (iy-1)*nx+ix\n# generated by assemble_gf.py\n"
        % (plane, hix, hiy, "inside" if inside else "OUTSIDE", h_xyz[0], h_xyz[1], h_xyz[2])
        + "\n".join(f"{d:.3f}" for d in dist) + "\n")
    manifest = {
        "matrix": "green_functions_matrix_1hz.npy", "shape": list(G.shape),
        "row_order": "((station_index * n_components + component_index) * n_points + time_index)",
        "column_order": "2*subfault_0based + mechanism (0 = strike-slip rake 0, 1 = dip-slip rake 90); unit slip ramp",
        "kernel": "dt * d/dt of the displacement response to a 1 m slip ramp over one output interval; "
                  "multiply (FFT-convolve, no dt) with slip rate [m/s] sampled at dt to get velocity [m/s]",
        "n_stations": M, "n_components": len(comps), "n_points": n_t, "dt_s": dt,
        "n_subfaults": n_sub, "n_usable_subfaults": n_rec,
        "station_order": [s["name"] for s in stations], "component_order": comps,
        "component_frame": "true geographic (solver grid axes rotated by each station's UTM convergence); Z/U = up, D = down",
        "plane": plane, "plane_meta": (planes_meta or {}).get(plane),
        "subfault_grid": {"nx_along_strike": grid_nx, "ny_down_dip": grid_ny,
                          "index_0based": "(iy-1)*nx + (ix-1), USGS file order"},
        "zero_columns_subfaults_1based": [int(s["index"]) for s in subfaults if int(s["index"]) - 1 not in set(sub_of_rec.tolist())],
        "mu_area": f"mu_area.npy (N m per m of slip; rho*Vs^2 at the receiver element x patch area {area[0]:.3e} m^2)",
        "force_amplitude_n": F0, "effective_strike_source": "receivers.csv strike_eff_deg (geographic strike + convergence)",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "kernel_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out/'green_functions_matrix_1hz.npy'} {G.shape}, mu_area.npy, usable_patch_mask.npy, subfault_distances.txt, kernel_manifest.json")


# ----------------------------------------------------------------------------
def validate(args):
    root = Path(args.root).resolve()
    summary, receivers, stations, subfaults = load_project(root)
    val = summary.get("validation")
    if not val:
        raise SystemExit("summary.json has no validation case")
    kc = summary["kernel_convention"]
    F0 = float(kc["force_amplitude_n"])
    dt = float(summary["time"]["station_dt_s"])
    n_rec = len(receivers)
    nrec = int(val["receiver_index"])
    vdir = root / "cases" / val["case"]
    comp = json.loads((vdir / "completion.json").read_text()) if (vdir / "completion.json").exists() else None
    src = (comp or {}).get("source_applied") or {}
    strike_eff = float(src.get("effective_strike_deg", val["strike_eff_deg_predicted"]))
    dip, rake = float(src.get("dip_deg", val["dip_deg"])), float(src.get("rake_deg", val["rake_deg"]))
    slip, area = float(src.get("slip_m", val["slip_m"])), float(src.get("area_m2", val["area_m2"]))
    mu_src = src.get("mu_Pa")
    v6 = v6_from_sdr(strike_eff, dip, rake)
    print(f"validation case {val['case']}: patch sf{val['subfault']:03d} = receiver {nrec}; "
          f"strike_eff solver {strike_eff:.4f} vs predicted {val['strike_eff_deg_predicted']:.4f}; dip {dip}, rake {rake}")
    # the reciprocal runs' number of samples
    n_t = min(detect_n_t(root, stations, ["X", "Y", "Z"], n_rec, summary["time"]["station_samples_expected"]), 10 ** 9)
    report = {"case": val["case"], "strike_eff_solver": strike_eff, "strike_eff_predicted": val["strike_eff_deg_predicted"],
              "stations": []}
    worst = 0.0
    for m, st in enumerate(stations):
        f = vdir / "outputfiles" / "stations" / f"station.{m}"
        t, u_srfh = read_station_columns(f, DISP_COLS)
        _, v_srfh = read_station_columns(f, VEL_COLS)
        nt = min(n_t, u_srfh.shape[1])
        u_srfh, v_srfh = u_srfh[:, :nt], v_srfh[:, :nt]
        rec = {"station": st["name"], "components": {}}
        for ik, k in enumerate(("X", "Y", "Z")):
            eps, mu, _ = load_case_strains(root / "cases" / f"{st['name']}_{k}", n_rec, n_t, cache=not args.no_cache, log=lambda *a: None)
            mu_n = mu[nrec]
            mu_used = mu_src if mu_src else mu_n
            u_rec = (mu_used * area * slip / F0) * (v6 @ eps[nrec])[:nt]
            v_rec = np.gradient(u_rec) / dt
            r = {"l2_disp_raw": rel_l2(u_srfh[ik], u_rec), "l2_vel_raw": rel_l2(v_srfh[ik], v_rec),
                 "peak_disp_srfh_m": float(np.max(np.abs(u_srfh[ik]))), "peak_disp_recon_m": float(np.max(np.abs(u_rec))),
                 "mu_receiver_Pa": float(mu_n), "mu_source_Pa": mu_src}
            lp_s, lp_r = lowpass(u_srfh[ik], dt), lowpass(u_rec, dt)
            if lp_s is not None:
                r["l2_disp_lowpass1hz"] = rel_l2(lp_s, lp_r)
                r["l2_vel_lowpass1hz"] = rel_l2(lowpass(v_srfh[ik], dt), lowpass(v_rec, dt))
            rec["components"][k] = r
            worst = max(worst, r.get("l2_disp_lowpass1hz", r["l2_disp_raw"]))
            print(f"  {st['name']} {k}: L2 disp raw {r['l2_disp_raw']:.4f}" +
                  (f", 1 Hz low-pass {r['l2_disp_lowpass1hz']:.4f}" if 'l2_disp_lowpass1hz' in r else "") +
                  f"; vel raw {r['l2_vel_raw']:.4f}; peaks {r['peak_disp_srfh_m']:.3e} / {r['peak_disp_recon_m']:.3e} m; "
                  f"mu rec {mu_n:.3e}" + (f" src {mu_src:.3e}" if mu_src else ""))
        report["stations"].append(rec)
    report["worst_relative_l2"] = worst
    (root / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"worst relative L2 (displacement, low-passed where scipy is available): {worst:.4f}  -> {'PASS' if worst < 0.02 else 'CHECK'} (expect ~0.01)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="recip_runs directory (summary.json, receivers.csv, cases/)")
    ap.add_argument("--plane", default="usgs", help="receiver plane to assemble (a name from summary.json planes, e.g. ellf_se; default usgs = the USGS plane of projects that have one). Output goes to <root>/kernels_<plane> when the project has extra planes")
    ap.add_argument("--out", default=None, help="output directory (default <root>/kernels)")
    ap.add_argument("--components", default="ENZ", help="output component order from N,E,Z(up),U,D,X,Y (default ENZ = east, north, up)")
    ap.add_argument("--save-displacement", action="store_true", help="also save the displacement ramp kernels (float32 npz)")
    ap.add_argument("--no-cache", action="store_true", help="do not write/read strain_tensor_cache.npz in the case dirs")
    ap.add_argument("--validate", action="store_true", help="compare the SRFH validation run with the reciprocal reconstruction")
    args = ap.parse_args()
    if args.validate:
        validate(args)
    else:
        assemble(args)


if __name__ == "__main__":
    main()
