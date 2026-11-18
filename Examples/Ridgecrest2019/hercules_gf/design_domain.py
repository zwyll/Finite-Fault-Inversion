#!/usr/bin/env python
"""
Candidate Hercules domains for Ridgecrest: a square box in the WGS84 UTM zone 11 frame (X = northing offset, Y = easting
offset from the SW corner origin, as the Hualien build), centred on the fault system. For each side length it counts the
strong-motion stations (FDSN inventory, HN channels) and NGL GNSS stations inside the box with a --margin from every
lateral face (CPML + margin), split by network, and reports the CFM fault extent margins.
Usage: design_domain.py [--sides 200,240,280] [--margin-km 8] [--centre-lat 35.73 --centre-lon -117.53]
"""
import argparse, csv, math, os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "Fault_geometry"))
from cfm_tsurf import tm_forward, WGS84

ap = argparse.ArgumentParser(); ap.add_argument("--sides", default="200,240,280,320"); ap.add_argument("--margin-km", type=float, default=8.0)
ap.add_argument("--centre-lat", type=float, default=35.73); ap.add_argument("--centre-lon", type=float, default=-117.53)
ap.add_argument("--depth-km", type=float, default=60.0); a = ap.parse_args()

def utm11(lat, lon):
    e, n = tm_forward(np.atleast_1d(lat), np.atleast_1d(lon), -117.0, *WGS84); return e, n
ce, cn = utm11(a.centre_lat, a.centre_lon); ce, cn = float(ce[0]), float(cn[0])
sm = list(csv.DictReader(open(os.path.join(R, "Station_data", "fdsn_station_inventory.csv"))))
sm = [r for r in sm if any(c.startswith("HN") for c in r["channels"].split())]
se, sn = utm11(np.array([float(r["lat"]) for r in sm]), np.array([float(r["lon"]) for r in sm]))
gn = [l.split() for l in open(os.path.join(R, "inversion", "gnss", "ngl_stations_200km.txt")) if not l.startswith("#")]
ge, gnn = utm11(np.array([float(r[1]) for r in gn]), np.array([float(r[2]) for r in gn]))
D = np.load(os.path.join(R, "Fault_geometry", "cfm_ridgecrest_summary.npz"))
flat = np.concatenate([D[k] for k in D.files if k.endswith("/lat") and "2019" not in k]); flon = np.concatenate([D[k] for k in D.files if k.endswith("/lon") and "2019" not in k])
fe, fn = utm11(flat, flon)
print(f"centre {a.centre_lat} {a.centre_lon} -> UTM11 E {ce/1e3:.1f} km N {cn/1e3:.1f} km; faults span E {(fe.min()-ce)/1e3:+.0f}..{(fe.max()-ce)/1e3:+.0f} km, N {(fn.min()-cn)/1e3:+.0f}..{(fn.max()-cn)/1e3:+.0f} km")
for side in [float(s) for s in a.sides.split(",")]:
    h = side * 1e3 / 2; m = a.margin_km * 1e3
    ins = lambda e, n: (np.abs(e - ce) <= h - m) & (np.abs(n - cn) <= h - m)
    ms = ins(se, sn); mg = ins(ge, gnn)
    nets = {}
    for r, ok in zip(sm, ms):
        if ok: nets[r["net"]] = nets.get(r["net"], 0) + 1
    # SW corner origin in lat/lon
    from cfm_tsurf import tm_inverse
    la0, lo0, _ = tm_inverse(np.array([ce - h]), np.array([cn - h]), -117.0, *WGS84)
    la1, lo1, _ = tm_inverse(np.array([ce + h]), np.array([cn + h]), -117.0, *WGS84)
    vol = side * side * a.depth_km
    print(f"side {side:.0f} km (margin {a.margin_km:g} km): SM stations {ms.sum():3d} {dict(sorted(nets.items()))}, GNSS {mg.sum():3d}; "
          f"SW corner {la0[0]:.4f} {lo0[0]:.4f}, NE corner {la1[0]:.4f} {lo1[0]:.4f}; volume {vol/1e6:.2f} Mkm3 (Hualien 240x150x97.5 = 3.51)")
