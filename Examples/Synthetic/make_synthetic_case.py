#!/usr/bin/env python
"""
Make a small synthetic test case for sa_inversion_heatbath_GPU_MPI_v2.py: a complete run directory that needs no
external data, no wave-propagation solver and little memory.

What the case is
- One fault plane (strike 30 deg, dip 70 deg) of 6 x 3 patches of 6 km, top edge at 1 km depth.
- 12 three-component stations and 16 GNSS sites at the surface, 8 to 58 km from the middle of the fault's top edge.
- Waveform kernels: far-field P and S waves of a point shear dislocation in a homogeneous whole space, with a short
  Gaussian pulse in place of the delta function. They stand in for the three-dimensional kernels of the other
  examples, which are too large for the repository. Static kernels: rectangular dislocations in a half-space
  (Okada, 1985; ../Hualien2024/inversion/gnss/okada85.py).
- A known ("true") rupture: two slip patches, a rake that turns along strike, rupture velocity that increases with
  depth, rise time tied to slip. The observations are the response of this rupture, computed with the forward
  model of the engine itself, plus noise.

The same kernels make the data and are used in the inversion, so the test checks the search of the engine (does it
find the rupture it was given), not the quality of the kernels.

Usage (from anywhere):
    python make_synthetic_case.py [--run-dir run] [--noise 0.03]
then
    cd run
    python ../../../sa_inversion_heatbath_GPU_MPI_v2.py
    python ../check_result.py

Files written to the run directory: kernel_manifest.json, run_config.json, green_functions_matrix_1hz.npy,
obs_velocity_raw.txt, subfault_distances.txt, fault_model.txt (holds the true rupture), mu_area.npy,
static_gnss_offsets.txt, static_gnss_green_functions.npy, stations.txt.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))

# ---- case definition -------------------------------------------------------------------------------------------
DT = 0.1                    # s
N_POINTS = 640              # 64 s
NX, NY = 6, 3               # patches along strike, down dip
DX = DY = 6.0               # km
STRIKE, DIP = 30.0, 70.0    # deg
TOP_DEPTH = 1.0             # km, depth of the top edge
HYPO_CELL = (2, 2)          # (ix, iy), 1-based: the rupture starts at the centre of this patch
VP, VS, RHO = 6000.0, 3460.0, 2700.0     # m/s, m/s, kg/m^3 (rigidity = RHO * VS**2 = 3.23e10 Pa)
PULSE_SIGMA = 0.4           # s, width of the Gaussian pulse of the kernels
LON0, LAT0 = 0.0, 0.0       # origin of the local frame; longitude and latitude are labels only
KM_PER_DEG = 111.195

# settings of the inversion (run_config.json); the engine documents every name
RUN_CONFIG = {
    "_comment": "Synthetic test case (Examples/Synthetic): joint inversion of 36 velocity traces at 0.05-0.25 Hz and "
                "48 static offsets for a known rupture. Zero start, fixed smoothing references, rise time tied to "
                "slip, amplitude term, rupture filter within a patch, as in the reference inversions of the other "
                "examples. Runs on a GPU when CuPy is present and on the CPU otherwise.",
    "INITIAL_MODEL": "zero",
    "INITIAL_RISE_S": 1.5,
    "INITIAL_VRUP_MPS": 2500.0,
    "SMOOTH_BASELINE_MODE": "fixed",
    "SLIP_SMOOTH_REF": 0.25,
    "RUP_SMOOTH_REF": 62500.0,
    "LAMBDA_SLIP": 2.0,
    "LAMBDA_RUP": 5.0,
    "LAMBDA_MOMENT": 10.0,
    "MOMENT_TARGET": None,          # filled with the moment of the true rupture
    "SLIP_BOUNDS": [0.0, 4.0],
    "RAKE_BOUNDS": [-25.0, 65.0],
    "T1_BOUNDS": [0.25, 1.5],
    "T2_BOUNDS": [0.25, 1.5],
    "V_RUP_MIN": 1.5,
    "V_RUP_MAX": 3.5,
    "HIGHPASS_CUTOFF_HZ": 0.05,
    "LOWPASS_CUTOFF_HZ": 0.25,
    "FROZEN_PARAMS": ["t1", "t2"],
    "RISE_TIME_MODE": "slip_scaled",
    "RISE_SCALE_S": 1.5,
    "RISE_MIN_S": 0.5,
    "RISE_MAX_S": 3.0,
    "AMP_MISFIT_WEIGHT": 2.0,
    "AMP_MISFIT_BANDS_HZ": [0.05, 0.1, 0.15, 0.25],
    "PATCH_SMEAR_KM": 6.0,
    "USE_STATIC_GNSS": True,
    "STATIC_GNSS_WEIGHT": 150.0,
    "STATIC_GNSS_USE_VERTICAL": True,
    "STATIC_GNSS_MIN_SIGMA": 0.002,
    "RNG_SEED": 1,
    "MAX_OUTER": 200,
    "INNER_PER_TEMP": 600,
    "CHECKPOINT_BASENAME": "synthetic_model",
    "FAST_GPU_MOVE": True,
    "FAST_CPU_MOVE": True,
}


def unit_vectors():
    """Along-strike and down-dip unit vectors in (east, north, down)."""
    phi, dip = math.radians(STRIKE), math.radians(DIP)
    s = np.array([math.sin(phi), math.cos(phi), 0.0])
    d = np.array([math.cos(phi) * math.cos(dip), -math.sin(phi) * math.cos(dip), math.sin(dip)])
    return s, d


def patch_centres():
    """Centres (east, north, depth in km) and grid indices (ix, iy, 1-based) of the patches, in the order
    index = (iy - 1) * NX + (ix - 1)."""
    s, d = unit_vectors()
    top = np.array([0.0, 0.0, TOP_DEPTH])
    xyz, ij = [], []
    for iy in range(1, NY + 1):
        for ix in range(1, NX + 1):
            xyz.append(top + (ix - 0.5 - NX / 2.0) * DX * s + (iy - 0.5) * DY * d)
            ij.append((ix, iy))
    return np.array(xyz), np.array(ij)


def true_rupture(ij):
    """Slip (m), rake (deg) and rupture velocity (m/s) of the known rupture on the patch grid."""
    ix, iy = ij[:, 0].astype(float), ij[:, 1].astype(float)
    slip = (2.2 * np.exp(-0.5 * (((ix - 4.3) / 1.1) ** 2 + ((iy - 1.7) / 0.8) ** 2))
            + 1.0 * np.exp(-0.5 * (((ix - 1.6) / 0.8) ** 2 + ((iy - 2.6) / 0.7) ** 2)))
    rake = 20.0 + 6.0 * (ix - 3.5)                 # 5 deg at one end, 35 deg at the other
    vrup = 2400.0 + 200.0 * (iy - 1.0)             # 2.4 km/s at the top, 2.8 km/s at the bottom
    return slip, rake, vrup


def station_layout():
    """Stations and GNSS sites (east, north in km) at the surface: fixed positions on rings around the fault."""
    sta = []
    for i in range(12):
        az = math.radians(15.0 + 30.0 * i)
        r = (22.0, 40.0, 58.0)[i % 3]
        sta.append((f"S{i + 1:02d}", r * math.sin(az), r * math.cos(az)))
    gnss = []
    for i in range(16):
        az = math.radians(22.5 * i)
        r = (8.0, 18.0, 30.0, 45.0)[i % 4]
        gnss.append((f"G{i + 1:02d}", r * math.sin(az), r * math.cos(az)))
    return sta, gnss


def moment_tensors():
    """Moment tensors per metre of slip and square metre of fault, divided by the rigidity, for rake 0 and rake 90,
    in (north, east, down) (Aki and Richards, 2002, eq. 4.88)."""
    phi, dip = math.radians(STRIKE), math.radians(DIP)
    n = np.array([-math.sin(dip) * math.sin(phi), math.sin(dip) * math.cos(phi), -math.cos(dip)])
    out = []
    for rake in (0.0, 90.0):
        lam = math.radians(rake)
        u = np.array([math.cos(lam) * math.cos(phi) + math.cos(dip) * math.sin(lam) * math.sin(phi),
                      math.cos(lam) * math.sin(phi) - math.cos(dip) * math.sin(lam) * math.cos(phi),
                      -math.sin(lam) * math.sin(dip)])
        out.append(np.outer(n, u) + np.outer(u, n))
    return out


def waveform_kernels(xyz, sta):
    """Kernel matrix, shape (n_stations * 3 * N_POINTS, 2 * n_patches): velocity (east, north, up) at the stations
    for a slip-rate sample of 1 m/s on a patch, far-field P and S waves in a whole space. Row and column order as in
    the engine: ((station * 3 + component) * N_POINTS + sample), (2 * patch + mechanism)."""
    n_p = len(xyz)
    G = np.zeros((len(sta), 3, N_POINTS, 2 * n_p))
    t = np.arange(N_POINTS) * DT
    mu_area = RHO * VS ** 2 * DX * DY * 1e6
    tensors = moment_tensors()

    def pulse_rate(t0):                      # time derivative of a unit-area Gaussian centred at t0
        a = (t - t0) / PULSE_SIGMA
        return -a / PULSE_SIGMA * np.exp(-0.5 * a * a) / (PULSE_SIGMA * math.sqrt(2.0 * math.pi))

    for i, (_, e, n) in enumerate(sta):
        for k in range(n_p):
            dv = np.array([n - xyz[k, 1], e - xyz[k, 0], 0.0 - xyz[k, 2]]) * 1e3     # north, east, down (m)
            r = float(np.linalg.norm(dv))
            g = dv / r
            for m, M in enumerate(tensors):
                Mg = M @ g
                rad_p = g * float(g @ Mg)
                rad_s = Mg - rad_p
                u = (np.outer(rad_p, pulse_rate(r / VP)) / (4.0 * math.pi * RHO * VP ** 3 * r)
                     + np.outer(rad_s, pulse_rate(r / VS)) / (4.0 * math.pi * RHO * VS ** 3 * r)) * mu_area * DT
                G[i, 0, :, 2 * k + m] = u[1]         # east
                G[i, 1, :, 2 * k + m] = u[0]         # north
                G[i, 2, :, 2 * k + m] = -u[2]        # up
    return G.reshape(len(sta) * 3 * N_POINTS, 2 * n_p)


def static_kernels(xyz, gnss):
    """Static offsets (east, north, up) at the GNSS sites for 1 m of strike slip and of dip slip on every patch."""
    sys.path.insert(0, os.path.join(REPO, "Examples", "Hualien2024", "inversion", "gnss"))
    from okada85 import okada_patch_enu
    ge = np.array([g[1] for g in gnss]); gn = np.array([g[2] for g in gnss])
    G = np.zeros((3 * len(gnss), 2 * len(xyz)))
    for k in range(len(xyz)):
        u_ss, u_ds = okada_patch_enu(ge, gn, xyz[k, 0], xyz[k, 1], xyz[k, 2], STRIKE, DIP, DX, DY)
        G[:, 2 * k] = u_ss.T.reshape(-1)
        G[:, 2 * k + 1] = u_ds.T.reshape(-1)
    return G


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default=os.path.join(HERE, "run"), help="run directory to create (default: ./run next to this script)")
    ap.add_argument("--noise", type=float, default=0.03, help="noise of the records, as a fraction of each station's peak velocity")
    ap.add_argument("--seed", type=int, default=2026, help="seed of the noise")
    args = ap.parse_args()
    run = os.path.abspath(args.run_dir)
    os.makedirs(run, exist_ok=True)

    xyz, ij = patch_centres()
    n_p = len(xyz)
    slip, rake, vrup = true_rupture(ij)
    sta, gnss = station_layout()
    hyp = xyz[(HYPO_CELL[1] - 1) * NX + (HYPO_CELL[0] - 1)]
    dist = np.linalg.norm(xyz - hyp, axis=1) * 1e3                       # m
    mu_area = np.full(n_p, RHO * VS ** 2 * DX * DY * 1e6)                # N m per metre of slip
    m0 = float(mu_area @ slip)
    cfg = dict(RUN_CONFIG, MOMENT_TARGET=float(f"{m0:.4e}"))
    rise = np.clip(cfg["RISE_SCALE_S"] * np.sqrt(slip), cfg["RISE_MIN_S"], cfg["RISE_MAX_S"])
    t_rup = dist / vrup

    # ---- layout, settings and geometry: the engine reads these when it is imported
    manifest = {
        "matrix": "green_functions_matrix_1hz.npy",
        "kernel": "far-field P and S waves of a point shear dislocation in a homogeneous whole space "
                  f"(Vp {VP:.0f} m/s, Vs {VS:.0f} m/s, density {RHO:.0f} kg/m^3), Gaussian pulse of {PULSE_SIGMA} s; "
                  "velocity for a slip-rate sample of 1 m/s (multiply, FFT-convolve without dt, with slip rate in m/s)",
        "row_order": "((station_index * n_components + component_index) * n_points + time_index)",
        "column_order": "2*subfault_0based + mechanism (0 = strike-slip rake 0, 1 = dip-slip rake 90)",
        "n_stations": len(sta), "n_components": 3, "n_points": N_POINTS, "dt_s": DT, "n_subfaults": n_p,
        "station_order": [s[0] for s in sta], "component_order": ["E", "N", "Z"],
        "plane_meta": {"name": "synthetic", "nx": NX, "ny": NY, "dx_km": DX, "dy_km": DY, "strike_deg": STRIKE, "dip_deg": DIP},
        "subfault_grid": {"nx_along_strike": NX, "ny_down_dip": NY, "index_0based": "(iy-1)*nx + (ix-1)"},
        "zero_columns_subfaults_1based": [],
    }
    with open(os.path.join(run, "kernel_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    with open(os.path.join(run, "run_config.json"), "w") as fh:
        json.dump(cfg, fh, indent=1)
    np.save(os.path.join(run, "mu_area.npy"), mu_area)
    with open(os.path.join(run, "subfault_distances.txt"), "w") as fh:
        fh.write(f"# straight-line distances (m) of {n_p} patches from the hypocentre\n")
        fh.write(f"# hypocentre: centre of patch (ix, iy) = {HYPO_CELL}, depth {hyp[2]:.3f} km\n")
        fh.writelines(f"{v:.5f}\n" for v in dist)
    lon = LON0 + xyz[:, 0] / (KM_PER_DEG * math.cos(math.radians(LAT0)))
    lat = LAT0 + xyz[:, 1] / KM_PER_DEG
    head = [
        "# Synthetic test case for sa_inversion_heatbath_GPU_MPI_v2.py (Examples/Synthetic/make_synthetic_case.py)",
        f"# {n_p} patches = {NX} along strike x {NY} down dip, {DX} km x {DY} km, order: index = (iy-1)*{NX} + (ix-1) + 1",
        "# columns 7 to 11 hold the TRUE rupture, from which the observations were computed",
        f"# strike_deg: {STRIKE}",
        f"# dip_deg: {DIP}",
        f"# hypocentre cell (ix, iy) = {HYPO_CELL}",
        "# lon and lat are labels of a local frame in km (origin 0, 0; 1 degree = 111.195 km)",
        "# depth = patch centre depth [km]",
        "# the inversion reads this file with skiprows=14, usecols=(1,2,3) -> lon, lat, depth",
        "# columns:",
        "# index  lon  lat  depth_km  ix  iy  slip_m  rake_deg  t_rup_s  t_rise_s  t_fall_s",
        "#", "#", "#",
    ]
    assert len(head) == 14
    with open(os.path.join(run, "fault_model.txt"), "w") as fh:
        fh.write("\n".join(head) + "\n")
        for k in range(n_p):
            fh.write(f"{k + 1:4d} {lon[k]:.6f} {lat[k]:.6f} {xyz[k, 2]:.6f} {ij[k, 0]:3d} {ij[k, 1]:3d} "
                     f"{slip[k]:.6f} {rake[k]:.4f} {t_rup[k]:.4f} {0.5 * rise[k]:.4f} {0.5 * rise[k]:.4f}\n")
    with open(os.path.join(run, "stations.txt"), "w") as fh:
        fh.write("# name  kind  east_km  north_km   (surface; kind = waveform station or GNSS site)\n")
        fh.writelines(f"{nm} waveform {e:9.3f} {n:9.3f}\n" for nm, e, n in sta)
        fh.writelines(f"{nm} gnss     {e:9.3f} {n:9.3f}\n" for nm, e, n in gnss)

    # ---- kernels
    G = waveform_kernels(xyz, sta)
    np.save(os.path.join(run, "green_functions_matrix_1hz.npy"), G)
    Gs = static_kernels(xyz, gnss)
    np.save(os.path.join(run, "static_gnss_green_functions.npy"), Gs)

    # ---- observations: the forward model of the engine for the true rupture, plus noise
    os.chdir(run)
    sys.path.insert(0, os.environ.get("FFI_ENGINE_DIR") or REPO)
    import sa_inversion_heatbath_GPU_MPI_v2 as sa
    x = np.zeros(5 * n_p)
    x[0:4 * n_p:4], x[1:4 * n_p:4] = slip, rake
    x[2:4 * n_p:4] = x[3:4 * n_p:4] = 0.5 * rise
    x[4 * n_p:] = vrup
    d = np.sum(sa.compute_per_subfault_contribs(x, G, subfault_distances=dist), axis=0)
    rng = np.random.default_rng(args.seed)
    D = d.reshape(len(sta), 3, N_POINTS)
    peak = np.abs(D).max(axis=(1, 2), keepdims=True)
    D_noisy = D + args.noise * peak * rng.standard_normal(D.shape)
    np.savetxt("obs_velocity_raw.txt", D_noisy.reshape(-1), fmt="%.8e")

    rake_r = np.radians(rake)
    off = (Gs[:, 0::2] @ (slip * np.cos(rake_r)) + Gs[:, 1::2] @ (slip * np.sin(rake_r))).reshape(len(gnss), 3)
    sig = np.array([0.002, 0.002, 0.005])                                # m: east, north, up
    off_noisy = off + sig * rng.standard_normal(off.shape)
    with open("static_gnss_offsets.txt", "w") as fh:
        fh.write("# name  lon  lat  dE  dN  dU  sE  sN  sU   (offsets and standard deviations in m; synthetic)\n")
        for (nm, e, n), o in zip(gnss, off_noisy):
            fh.write(f"{nm} {LON0 + e / KM_PER_DEG:.6f} {LAT0 + n / KM_PER_DEG:.6f} {o[0]:.5f} {o[1]:.5f} {o[2]:.5f} "
                     f"{sig[0]:.4f} {sig[1]:.4f} {sig[2]:.4f}\n")

    mw = (math.log10(m0) - 9.1) / 1.5
    print(f"\nsynthetic case written to {run}")
    print(f"  fault: {NX} x {NY} patches of {DX:g} km, strike {STRIKE:g}, dip {DIP:g}; {len(sta)} stations, {len(gnss)} GNSS sites")
    print(f"  true rupture: peak slip {slip.max():.2f} m, moment {m0:.3e} N m (Mw {mw:.2f}), rupture ends at {t_rup.max():.1f} s")
    print(f"  records: {3 * len(sta)} traces of {N_POINTS} samples at {DT:g} s, peak {np.abs(D).max() * 100:.1f} cm/s, noise {args.noise:.0%} of each station's peak")
    print(f"  static offsets: largest {np.abs(off).max() * 100:.1f} cm")
    print("next:  cd " + os.path.relpath(run, os.getcwd() if os.getcwd() != run else HERE)
          + "   and   python <repository>/sa_inversion_heatbath_GPU_MPI_v2.py   then   python <repository>/Examples/Synthetic/check_result.py")


if __name__ == "__main__":
    main()
