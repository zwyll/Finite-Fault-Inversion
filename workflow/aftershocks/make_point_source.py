#!/usr/bin/env python
"""
Single-point SRFH source for a Hercules forward run of an aftershock: coords/strike/dip/rake/slip/area/slipfunction/source.in
in the gen_rupture.py format. slip = M0 / (mu * area) with mu = rho * Vs^2 interpolated from the 3-D material grid at the
CWA hypocentre (Hercules computes the moment with the element's own mu, so the realised M0 may differ by the local material
contrast; it is printed). Triangle moment-rate (rise, fall) as in recip_point_source.py.
  python make_point_source.py --event 20240422182652 --out src_20240422182652 [--mat <dir with index/x/y/z/vs/rho .in>]
"""
import argparse, csv, os, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--event", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--mat", default="/tmp/claude-1000/-home-zwyll-Research/05897414-fba7-4248-ac15-0c18b0a8051e/scratchpad/mat")
ap.add_argument("--area", type=float, default=1.0e6); ap.add_argument("--dt", type=float, default=0.01)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
e = {r["event"]: r for r in csv.DictReader(open(os.path.join(HERE, "events_0422.csv")))}[a.event]
lat, lon, dep_km, M0, mw = float(e["lat"]), float(e["lon"]), float(e["depth_km"]), float(e["M0_Nm"]), float(e["Mww"])
# --- mu at the hypocentre from the material grid (origin 22.5 N, 120.8 E; x north, y east, 500 m)
idx = np.loadtxt(f"{a.mat}/index.in", skiprows=1).astype(int); z = np.loadtxt(f"{a.mat}/z.in", skiprows=1)
vs = np.loadtxt(f"{a.mat}/vs.in", skiprows=1); rho = np.loadtxt(f"{a.mat}/rho.in", skiprows=1)
xs = np.loadtxt(f"{a.mat}/x.in", skiprows=1); ys = np.loadtxt(f"{a.mat}/y.in", skiprows=1)
xn = (lat - 22.5) * 111.2e3; ye = (lon - 120.8) * 111.2e3 * np.cos(np.radians(22.5))
ix = int(round(xn / 500.0)); iy = int(round(ye / 500.0))
# column ordering: try both (ix major / iy major) and pick the one whose z profile exists; grid is 481 (x) x 301 (y)
col = ix * len(ys) + iy
starts = np.append(idx, len(z)); a0, b0 = starts[col], starts[col + 1]
zc, vc, rc = z[a0:b0], vs[a0:b0], rho[a0:b0]
zq = dep_km * 1e3 + 3750.0            # material z is measured from the domain top (3750 m above sea level)
v_h = np.interp(zq, zc, vc); r_h = np.interp(zq, zc, rc)
if r_h < 100: r_h *= 1000.0          # rho.in is in g/cm3
mu = r_h * v_h ** 2
slip = M0 / (mu * a.area)
T = 5.0 * 10 ** (0.5 * (mw - 6.1)); rise, fall = 0.6 * T, 0.4 * T
dt = a.dt; t = np.arange(0.0, rise + fall + dt, dt)
s = np.where(t < rise, t / rise, np.clip((rise + fall - t) / fall, 0, None))
cum = np.concatenate([[0.0], np.cumsum(0.5 * (s[1:] + s[:-1]) * dt)]); cum /= cum[-1]; cum = np.append(cum, [1.0, 1.0])
os.makedirs(a.out, exist_ok=True)
open(f"{a.out}/coords.in", "w").write(f"{lon:.6f} {lat:.6f} {dep_km * 1e3:.3f}\n")
for name, val in (("strike", e["np1_strike"]), ("dip", e["np1_dip"]), ("rake", e["np1_rake"])):
    open(f"{a.out}/{name}.in", "w").write(f"{float(val):.4f}\n")
open(f"{a.out}/slip.in", "w").write(f"{slip:.6f}\n"); open(f"{a.out}/area.in", "w").write(f"{a.area:.4f}\n")
open(f"{a.out}/slipfunction.in", "w").write(f"{len(cum)}\n0.0000\n{dt}\n" + "\n".join(f"{v:.6f}" for v in cum) + "\n")
src = open(os.path.join(HERE, "..", "broadband", "rupture_r16d_rs05_dx05", "source.in")).read()
import re
src = re.sub(r"number_of_point_sources   =\s+\d+", "number_of_point_sources   =  1", src)
src = re.sub(r"# gen_rupture.py.*\n", f"# make_point_source.py: aftershock {a.event} (CWA hypocentre, USGS W-phase np1, triangle STF)\n", src)
open(f"{a.out}/source.in", "w").write(src)
print(f"{a.event}: ({lat}, {lon}, {dep_km} km) Mw {mw} M0 {M0:.2e} N m; material at hypocentre Vs {v_h:.0f} m/s rho {r_h:.0f} -> mu {mu:.2e} Pa; "
      f"slip {slip:.3f} m on {a.area:.0e} m2; triangle {rise:.2f}+{fall:.2f} s; np1 {e['np1_strike']}/{e['np1_dip']}/{e['np1_rake']} -> {a.out}")
