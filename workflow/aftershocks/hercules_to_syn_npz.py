#!/usr/bin/env python
"""Pack a Hercules point-source run (station.N files, solver frame) into the syn_<event>.npz layout of recip_point_source.py
(v[84, E/N/Up, n_t] velocity, dt, stations, receiver json with lat/lon/plane/subfault) so compare_aftershock.py can be used.
  python hercules_to_syn_npz.py --stations ../broadband/<case>/stations --event 20240422182652 --out syn_<event>_hercules2hz.npz"""
import argparse, csv, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "broadband"))
from compare_bb import load_hercules_stations
ap = argparse.ArgumentParser(); ap.add_argument("--stations", required=True); ap.add_argument("--event", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--manifest", default=os.path.join(HERE, "..", "kernels_v2", "usgs", "kernel_manifest.json"))
ap.add_argument("--stations-csv", default=os.path.join(HERE, "..", "..", "hercules_gf", "build_v2", "stations.csv"))
a = ap.parse_args()
man = json.load(open(a.manifest)); order, dt, n_t = man["station_order"], float(man["dt_s"]), int(man["n_points"])
st = {r["name"]: r for r in csv.DictReader(open(a.stations_csv))}
conv = np.array([float(st[s]["convergence_deg"]) for s in order])
v = load_hercules_stations(a.stations, len(order), n_t, dt, conv)
e = {r["event"]: r for r in csv.DictReader(open(os.path.join(HERE, "events_0422.csv")))}[a.event]
rec = {"lat": e["lat"], "lon": e["lon"], "depth_km": e["depth_km"], "plane": "hercules-2Hz-point", "subfault": a.event, "mechanism_np1": [e["np1_strike"], e["np1_dip"], e["np1_rake"]], "M0_Nm": e["M0_Nm"]}
np.savez(a.out, v=v.astype(np.float32), dt=dt, stations=np.array(order), receiver=json.dumps(rec))
print(f"wrote {a.out}: {v.shape}, PGV median {np.median(np.abs(v).max(axis=(1, 2))):.3e} m/s")
