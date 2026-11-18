#!/usr/bin/env python
"""
Select the force-source stations for the Ridgecrest reciprocity runs from the FDSN inventory and the waveform fetch
manifests, in the ROTATED Hercules frame of model_build/<model>/build_provenance.json (x = c*N + s*E, y = -s*N + c*E).
Keep a station when: strong-motion (HN) data were fetched for the M7.1, it lies inside the domain and >= --min-margin-m
from every lateral face. Writes stations.txt (name lat lon; name = NET.STA) and stations_all.csv (every HN station of the
inventory with frame coordinates, margin, data flags, selection reason). Also counts the NGL GNSS sites inside the box.
"""
import argparse, csv, json, math, os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "Fault_geometry")); from cfm_tsurf import tm_forward, WGS84

ap = argparse.ArgumentParser(); ap.add_argument("--provenance", default=os.path.join(R, "hercules_gf", "model_build", "model_240km_az40", "build_provenance.json"))
ap.add_argument("--min-margin-m", type=float, default=8000.0); ap.add_argument("--flag-margin-m", type=float, default=10000.0)
ap.add_argument("--out-stations", default=os.path.join(R, "hercules_gf", "stations.txt")); ap.add_argument("--out-csv", default=os.path.join(R, "hercules_gf", "stations_all.csv"))
a = ap.parse_args()
P = json.load(open(a.provenance)); F = P["frame"]
lat0, lon0 = F["origin_lat_lon"]; e0, n0 = F["origin_easting_northing"]; az = F["azimuth_deg"]; LX, LY = F["len_x_north_m"], F["len_y_east_m"]
zone = F["utm_zone"]; lon0z = (zone - 1) * 6 - 180 + 3; c, s = math.cos(math.radians(az)), math.sin(math.radians(az))
def frame_xy(lat, lon):
    e, n = tm_forward(np.atleast_1d(lat), np.atleast_1d(lon), lon0z, *WGS84); N, E = n - n0, e - e0
    return c * N + s * E, -s * N + c * E
inv = list(csv.DictReader(open(os.path.join(R, "Station_data", "fdsn_station_inventory.csv"))))
have = {}
for ev in ("ci38457511", "ci38443183"):
    mp = os.path.join(R, "Station_data", ev, "fetch_manifest.csv")
    have[ev] = {f"{r['net']}.{r['sta']}" for r in csv.DictReader(open(mp)) if " tr " in r["status"]} if os.path.exists(mp) else set()
# CESMD (CGS, CE) free-field stations: processed records from Station_data/read_cesmd.py (usable + GPS-timed)
ce = {}
for ev in ("ci38457511", "ci38443183"):
    mp = os.path.join(R, "Station_data", ev, "cesmd_manifest.csv")
    if not os.path.exists(mp): continue
    for r in csv.DictReader(open(mp)):
        if r["usable"] != "True": continue
        e = ce.setdefault(r["code"], {"lat": float(r["lat"]), "lon": float(r["lon"]), "timing_ok": True, "data": set(), "name": r["name"], "elev": r.get("elev_m", "")})
        e["data"].add(ev); e["timing_ok"] = e["timing_ok"] and r["timing_ok"] == "True"
inv = [r for r in inv if not (r["net"] == "CE" and f"CE{r['sta']}" in ce)]        # replace inventory-only CE rows by the CESMD ones
for code, e in ce.items():
    lat0_, lon0_ = 35.7695, -117.5993
    inv.append({"net": "CE", "sta": code[2:], "lat": e["lat"], "lon": e["lon"], "elev_m": e["elev"], "channels": "HNE HNN HNZ",
                "dist_km": f"{math.hypot((e['lat']-lat0_)*111.2, (e['lon']-lon0_)*111.2*math.cos(math.radians(lat0_))):.1f}", "sources": "CESMD",
                "_ce_data": e["data"], "_timing_ok": e["timing_ok"]})
rows = []
for r in inv:
    if not any(ch.startswith("HN") for ch in r["channels"].split()): continue
    name = f"{r['net']}.{r['sta']}"; lat, lon = float(r["lat"]), float(r["lon"])
    x, y = frame_xy(lat, lon); x, y = float(x[0]), float(y[0])
    inside = 0 <= x <= LX and 0 <= y <= LY; margin = min(x, LX - x, y, LY - y) if inside else -1.0
    if "_ce_data" in r:
        d71, d64 = "ci38457511" in r["_ce_data"], "ci38443183" in r["_ce_data"]; timing_ok = r["_timing_ok"]
    else:
        d71, d64 = name in have["ci38457511"], name in have["ci38443183"]; timing_ok = True
    sel = inside and margin >= a.min_margin_m and d71 and timing_ok
    reason = "selected" if sel else ("outside domain" if not inside else f"margin {margin:.0f} m" if margin < a.min_margin_m else "no M7.1 data" if not d71 else "timing not GPS (CESMD)")
    rows.append({"name": name, "net": r["net"], "sta": r["sta"], "lat": lat, "lon": lon, "elev_m": r["elev_m"], "epi_dist_km": r["dist_km"], "x_m": round(x, 1), "y_m": round(y, 1),
                 "inside_domain": inside, "min_lateral_margin_m": round(margin, 1) if inside else "", "near_boundary": bool(inside and margin < a.flag_margin_m),
                 "data_m71": d71, "data_m64": d64, "timing_ok": timing_ok, "source": "CESMD" if "_ce_data" in r else "FDSN", "channels": r["channels"], "selected": sel, "reason": reason})
rows.sort(key=lambda r: float(r["epi_dist_km"]))
with open(a.out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
sel = [r for r in rows if r["selected"]]
with open(a.out_stations, "w") as f:
    f.write("# Output stations for the Green's-function runs: name lat lon (name = NET.STA)\n# depth 0 = ground surface (Hercules adds the local topographic elevation).\n")
    f.write(f"# Generated by select_stations.py: {len(sel)} strong-motion stations with M7.1 HN data (FDSN: CI/NP; CESMD: CE free-field, GPS-timed) inside the {LX/1e3:.0f} x {LY/1e3:.0f} km domain\n"
            f"# (origin {lat0}, {lon0}, azimuth {az}) and >= {a.min_margin_m:.0f} m from its lateral faces. {sum(1 for r in sel if r['near_boundary'])} within {a.flag_margin_m/1e3:.0f} km of a face.\n")
    for r in sel: f.write(f"{r['name']:<10s} {r['lat']:.6f} {r['lon']:.6f}\n")
nets = {}
for r in sel: nets[r["net"]] = nets.get(r["net"], 0) + 1
print(f"selected {len(sel)} stations {nets}; with M6.4 data too: {sum(1 for r in sel if r['data_m64'])}; inside with margin but no data: {sum(1 for r in rows if r['inside_domain'] and not r['data_m71'] and r['min_lateral_margin_m'] != '' and r['min_lateral_margin_m'] >= a.min_margin_m)}; CESMD inside but excluded: {[r['name'] + ' (' + r['reason'] + ')' for r in rows if r['source'] == 'CESMD' and r['inside_domain'] and not r['selected']]}")
print("dropped for margin:", [r["name"] for r in rows if r["inside_domain"] and r["data_m71"] and not r["selected"]])
for lim in (60, 100, 150): print(f"  selected within {lim} km of the epicentre: {sum(1 for r in sel if float(r['epi_dist_km']) <= lim)}")
gn = [l.split() for l in open(os.path.join(R, "inversion", "gnss", "ngl_offsets_m71.txt")) if not l.startswith("#")]
gx, gy = frame_xy(np.array([float(g[2]) for g in gn]), np.array([float(g[1]) for g in gn]))
ing = (gx >= a.min_margin_m) & (gx <= LX - a.min_margin_m) & (gy >= a.min_margin_m) & (gy <= LY - a.min_margin_m)
print(f"GNSS sites with M7.1 offsets inside the domain (margin): {ing.sum()} of {len(gn)}")
