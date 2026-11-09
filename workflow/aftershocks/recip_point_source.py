#!/usr/bin/env python
"""
Point-source synthetics at the 84 kernel stations from the reciprocal strain subset
(strain_subset_aftershocks.npz, extracted on Horizon from the v2 FORCE cases: eps[station, force dir X/Y/Z,
receiver, 6, time] in the solver frame X north-grid, Y east-grid, Z down).

Reciprocity: the displacement component k at station m from a moment tensor M at receiver point n with
source time history s(t) (moment rate normalised to unit integral) is
    u_k(m, t) = (1/F0) * sum_ij M_ij * eps_ij^(m,k)(n, t) (*) s(t)     [eps recorded for a force F0 * ramp(t)]
where the ramp is Hercules' held linear ramp over one output interval dt, so the strain response is to a
step-like force with a dt-wide ramp: the moment-rate convolution uses d/dt of the strain (per unit dt) with
the moment-rate function sampled at dt (same convention as assemble_gf.py / the inversion kernels).

Usage
  python recip_point_source.py --validate               # compare with kernels_v2/cwa_ese columns (sf21, sf34, sf35, sf18, sf19, sf33)
  python recip_point_source.py --receiver 427 --strike 209.5 --dip 28.1 --rake 98.8 --m0 1.56e18 \
         --stf triangle --rise 3 --fall 2 --out syn_us6000mt0r_rec427.npz
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SUBSET = os.path.join(HERE, "strain_subset_aftershocks.npz")


def v6_from_sdr(strike_deg, dip_deg, rake_deg):
    """Double-couple orientation tensor packed as (XX,YY,ZZ,2XY,2YZ,2XZ) in the solver frame (x north, y east, z down)."""
    s, d, r = np.deg2rad([strike_deg, dip_deg, rake_deg])
    n = np.array([-np.sin(s) * np.sin(d), np.cos(s) * np.sin(d), -np.cos(d)])
    t = np.array([np.cos(r) * np.cos(s) + np.sin(r) * np.sin(s) * np.cos(d),
                  np.cos(r) * np.sin(s) - np.sin(r) * np.cos(s) * np.cos(d),
                  -np.sin(r) * np.sin(d)])
    v = np.outer(n, t) + np.outer(t, n)
    return np.array([v[0, 0], v[1, 1], v[2, 2], 2 * v[0, 1], 2 * v[1, 2], 2 * v[0, 2]])


def rotation_rows(convergence_deg):
    c, s = np.cos(np.radians(convergence_deg)), np.sin(np.radians(convergence_deg))
    # rows: true E, true N, Up as combinations of solver (X north-grid, Y east-grid, Z down)
    return np.array([[-s, c, 0.0], [c, s, 0.0], [0.0, 0.0, -1.0]])


def load_subset(path=None):
    d = np.load(path or SUBSET)
    meta = json.loads(str(d["receiver_meta"]))
    return d, meta


def ramp_response(d, meta, rec_index, strike, dip, rake, m0=1.0, geographic_strike=True):
    """Displacement (84, 3[E,N,Up], n_t) at every station for a 1-ramp (over dt) moment release M0 at the receiver.
    The strike is geographic; Hercules' effective strike adds the receiver's grid convergence."""
    recs = list(d["receiver_index"])
    j = recs.index(rec_index)
    r = meta[j]
    strike_eff = strike + (float(r["strike_eff_deg"]) - float(r["strike_deg"])) if geographic_strike else strike
    v6 = v6_from_sdr(strike_eff, dip, rake)
    eps = d["eps"][:, :, j].astype(np.float64)          # (84, 3 force dirs, 6, n_t)
    u_solver = np.einsum("c,mkct->mkt", v6, eps) * (m0 / float(d["F0"]))   # (84, k, t): u_k from force dir k
    conv = d["convergence_deg"]
    u = np.stack([rotation_rows(cv) @ u_solver[m] for m, cv in enumerate(conv)])  # (84, 3, t)
    return u


def velocity_from_ramp(u_ramp, dt, stf):
    """Velocity for an arbitrary moment-rate history: v = (d/dt u_ramp) (*) (M0-normalised moment rate * dt), same
    convention as the inversion (G = dt * du/dt convolved with slip rate sampled at dt, no dt factor)."""
    g = np.gradient(u_ramp, axis=-1)                     # dt * du/dt per unit ramp
    n_t = u_ramp.shape[-1]
    n = 1
    while n < 2 * n_t:
        n *= 2
    G = np.fft.rfft(g, n, axis=-1)
    S = np.fft.rfft(stf / dt, n)                         # moment-rate fraction per second (stf sums to 1 per sample)
    return np.fft.irfft(G * S, n, axis=-1)[..., :n_t]


def make_stf(kind, dt, n_t, rise, fall, delay=0.0):
    t = np.arange(n_t) * dt - delay
    if kind == "triangle":
        s = np.where(t < rise, t / max(rise, dt), np.where(t < rise + fall, (rise + fall - t) / max(fall, dt), 0.0))
        s = np.clip(s, 0.0, None)
    elif kind == "cosine":
        T = rise + fall
        s = np.where((t >= 0) & (t < T), 0.5 * (1 - np.cos(2 * np.pi * t / T)), 0.0)
    else:
        raise SystemExit(kind)
    s /= s.sum()          # unit integral in samples -> moment rate * dt has integral M0
    return s


def validate():
    """Receivers on the cwa_ese plane: compare the strike-slip / dip-slip unit-slip ramp kernels with the
    kernels_v2/cwa_ese matrix columns (mu * area scaling, the plane's own strike/dip)."""
    d, meta = load_subset()
    man = json.load(open(os.path.join(HERE, "..", "kernels_v2", "cwa_ese", "kernel_manifest.json")))
    G = np.load(os.path.join(HERE, "..", "kernels_v2", "cwa_ese", "green_functions_matrix_1hz.npy"), mmap_mode="r")
    n_t = man["n_points"]
    worst = 0.0
    for j, r in enumerate(meta):
        if r["plane"] != "cwa_ese":
            continue
        sf = int(r["subfault"]) - 1
        mu_area = float(d["mu"][j]) * float(r["area_m2"])
        for mech, rake in ((0, 0.0), (1, 90.0)):
            u = ramp_response(d, meta, int(r["receiver_index"]), float(r["strike_deg"]), float(r["dip_deg"]), rake, m0=mu_area)
            g = np.gradient(u, axis=-1)                     # (84, 3, n_t)
            col = np.asarray(G[:, 2 * sf + mech]).reshape(man["n_stations"], man["n_components"], n_t)
            rel = np.linalg.norm(g - col) / np.linalg.norm(col)
            worst = max(worst, rel)
            print(f"rec {r['receiver_index']} cwa_ese sf{sf+1:03d} mech {mech}: rel L2 vs kernel column {rel:.2e}  "
                  f"(peak {np.abs(col).max():.3e} vs {np.abs(g).max():.3e})")
    print(f"worst {worst:.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--receiver", type=int)
    ap.add_argument("--strike", type=float)
    ap.add_argument("--dip", type=float)
    ap.add_argument("--rake", type=float)
    ap.add_argument("--m0", type=float, default=1.0)
    ap.add_argument("--stf", default="triangle")
    ap.add_argument("--rise", type=float, default=3.0)
    ap.add_argument("--fall", type=float, default=2.0)
    ap.add_argument("--delay", type=float, default=0.0, help="centroid-time style delay of the STF onset [s]")
    ap.add_argument("--out")
    ap.add_argument("--subset", default=SUBSET, help="strain_subset_<tag>.npz (default: the 12-receiver 2026-11-07 subset)")
    a = ap.parse_args()
    if a.validate:
        return validate()
    d, meta = load_subset(a.subset)
    dt = float(d["dt"])
    u = ramp_response(d, meta, a.receiver, a.strike, a.dip, a.rake, m0=a.m0)
    n_t = u.shape[-1]
    stf = make_stf(a.stf, dt, n_t, a.rise, a.fall, a.delay)
    v = velocity_from_ramp(u, dt, stf)
    r = meta[list(d["receiver_index"]).index(a.receiver)]
    out = a.out or f"syn_rec{a.receiver}.npz"
    np.savez(out, v=v.astype(np.float32), dt=dt, stations=d["station_names"], components=["E", "N", "Z"],
             receiver=json.dumps(r), strike=a.strike, dip=a.dip, rake=a.rake, m0=a.m0, stf=a.stf, rise=a.rise, fall=a.fall,
             delay=a.delay)
    pgv = np.abs(v).max(axis=(1, 2))
    print(f"wrote {out}: velocity (84, 3, {n_t}) at dt {dt}; source rec {a.receiver} {r['plane']} sf{r['subfault']} "
          f"({float(r['lat']):.3f}, {float(r['lon']):.3f}, {float(r['depth_m_sea_level'])/1e3:.1f} km), M0 {a.m0:.2e} N m, "
          f"{a.stf} {a.rise}+{a.fall} s; PGV median {np.median(pgv):.2e} max {pgv.max():.2e} m/s")


if __name__ == "__main__":
    main()
