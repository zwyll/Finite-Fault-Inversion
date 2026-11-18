#!/usr/bin/env python
"""
Join the per-plane Hercules reciprocity kernels (assemble_gf.py --plane ...) into one multi-plane kernel library for
the joint inversion of the Ridgecrest 2019 events:
  kernels/all/green_functions_matrix_1hz.npy   (n_sta*3*n_points, 2*n_patches) columns = planes in order, patch order
                                                (iy-1)*nx+ix inside each plane, 2k = strike-slip (rake 0), 2k+1 = dip-slip
  kernels/all/mu_area.npy                       per patch rho*Vs^2*area
  kernels/all/fault_model.txt                   14-line header + index lon lat depth_km ix iy slip rake t_rup t_rise t_fall
                                                plane_id strike_deg dip_deg (extra columns 12-14; the inversion reads
                                                skiprows=14 and takes what it needs)
  kernels/all/subfault_distances_<event>.txt    3-D distance [m] from the event's hypocentre cell centre to every patch
                                                (straight line across planes; v_rup * t_rup = distance in the code)
  kernels/all/neighbours.json                   smoothing graph: first-order pairs (within planes + the named junctions),
                                                number of missing neighbours per patch (zero-slip padding) and the
                                                second-order triplets along grid lines (rupture-velocity curvature term)
  kernels/all/kernel_manifest.json              station order etc. + the plane table and patch offsets
Usage: python assemble_multiplane.py [--kernels kernels] [--planes ellf_nw,ellf_se,sllf] [--junctions ellf_nw:ellf_se]
"""
import argparse, csv, json, os, sys
from datetime import datetime, timezone
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--kernels", default=os.path.join(HERE, "kernels"), help="directory holding kernels_<plane>/")
ap.add_argument("--planes", default="ellf_nw,ellf_se,sllf")
ap.add_argument("--junctions", default="ellf_nw:ellf_se", help="plane pairs whose adjacent ends are smoothed across (same iy, nearest ends)")
ap.add_argument("--subfaults", default=os.path.join(ROOT, "hercules_gf", "build", "subfaults.csv"))
ap.add_argument("--planes-json", default=os.path.join(ROOT, "hercules_gf", "planes_ridgecrest.json"))
ap.add_argument("--out", default=None, help="default <kernels>/all")
ap.add_argument("--dtype", default="float64", help="float64 (as the planes) or float32 to halve the file")
a = ap.parse_args()
planes = a.planes.split(",")
out = a.out or os.path.join(a.kernels, "all")
os.makedirs(out, exist_ok=True)

PJ = json.load(open(a.planes_json))
pmeta = {p["name"]: p for p in PJ["planes"]}
hyps = {"m71": PJ["hypocentre"], "m64": PJ["hypocentre_m64"]}
rows_all = list(csv.DictReader(open(a.subfaults)))

# ---- patch table in kernel column order -------------------------------------------------------------------------------
patches, plane_tab, offset = [], [], 0
man0 = None
mats, mu_list, usable_list = [], [], []
for pid, name in enumerate(planes):
    kd = os.path.join(a.kernels, f"kernels_{name}")
    man = json.load(open(os.path.join(kd, "kernel_manifest.json")))
    if man0 is None:
        man0 = man
    else:
        for k in ("station_order", "component_order", "n_points", "dt_s", "n_stations", "n_components"):
            assert man[k] == man0[k], (name, k)
    pm = man["plane_meta"]; nx, ny = int(pm["nx"]), int(pm["ny"])
    rows = sorted([r for r in rows_all if r["plane"] == name], key=lambda r: int(r["index"]))
    assert len(rows) == nx * ny == man["n_subfaults"], (name, len(rows), nx, ny, man["n_subfaults"])
    for k, r in enumerate(rows):
        assert int(r["iy"]) == k // nx + 1 and int(r["ix"]) == k % nx + 1, (name, k, r["ix"], r["iy"])
        patches.append(dict(index=offset + k + 1, plane=name, plane_id=pid, k_local=k, ix=int(r["ix"]), iy=int(r["iy"]), lon=float(r["lon"]), lat=float(r["lat"]),
                            depth_km=float(r["depth_km"]), strike=float(r["strike_deg"]), dip=float(r["dip_deg"]), rake_prior=float(pm.get("rake_deg", 0.0)),
                            x=float(r["x_north_m"]), y=float(r["y_east_m"]), z=float(r["z_solver_m"]), topo_m=float(r["topo_height_m"]),
                            area_m2=float(r["area_m2"]), usable=r["usable"] == "True"))
    print(f"{name}: {nx}x{ny} patches, strike {pm['strike_deg']} dip {pm['dip_deg']} rake prior {pm.get('rake_deg')}, columns {2*offset}..{2*(offset+nx*ny)-1}", flush=True)
    G = np.load(os.path.join(kd, "green_functions_matrix_1hz.npy"), mmap_mode="r")
    assert G.shape == (man0["n_stations"] * man0["n_components"] * man0["n_points"], 2 * nx * ny), G.shape
    mats.append(G); mu_list.append(np.load(os.path.join(kd, "mu_area.npy")).reshape(-1))
    um = os.path.join(kd, "usable_patch_mask.npy")
    usable_list.append(np.load(um).reshape(-1).astype(bool) if os.path.exists(um) else np.ones(nx * ny, bool))
    plane_tab.append(dict(name=name, plane_id=pid, nx=nx, ny=ny, dx_km=pm["dx_km"], dy_km=pm["dy_km"], strike_deg=pm["strike_deg"], dip_deg=pm["dip_deg"],
                          rake_prior_deg=pm.get("rake_deg", 0.0), patch_offset_0based=offset, n_patches=nx * ny, hypocenter=pm.get("hypocenter"),
                          description=pm.get("description", "")))
    offset += nx * ny
n_p = offset
mu_area = np.concatenate(mu_list); usable = np.concatenate(usable_list)
assert mu_area.size == n_p == len(patches)
X = np.array([[p["x"], p["y"], p["z"]] for p in patches])

# ---- hypocentre distances for both events ------------------------------------------------------------------------------
def cell_xyz(name, ix, iy):
    pm = pmeta[name]; nx, ny = pm["nx"], pm["ny"]
    pp = [p for p in patches if p["plane"] == name]
    c = lambda i, j: np.array([[p["x"], p["y"], p["z"]] for p in pp if p["ix"] == i and p["iy"] == j][0])
    c11 = c(1, 1)
    av = (c(nx, 1) - c11) / (nx - 1); bv = (c(1, ny) - c11) / (ny - 1)
    inside = 1 <= ix <= nx and 1 <= iy <= ny
    return c11 + (ix - 1) * av + (iy - 1) * bv, inside

dist_files = {}
for ev, hyp_name, (pl, hix, hiy) in (("m71", "hypocentre", ("ellf_se", pmeta["ellf_se"]["hypo_ix"], pmeta["ellf_se"]["hypo_iy"])),
                                      ("m64", "hypocentre_m64", ("sllf", pmeta["sllf"]["hypo_ix"], pmeta["sllf"]["hypo_iy"]))):
    h, inside = cell_xyz(pl, hix, hiy)
    d = np.linalg.norm(X - h, axis=1)
    fn = os.path.join(out, f"subfault_distances_{ev}.txt")
    with open(fn, "w") as f:
        f.write(f"# distance [m] from the {ev} hypocentre cell centre (plane {pl}, cell ix {hix} iy {hiy}, {'inside' if inside else 'OUTSIDE'} the plane; solver x/y/z {h[0]:.1f} {h[1]:.1f} {h[2]:.1f}; "
                f"catalogue {hyps[ev]['lat']} {hyps[ev]['lon']} {hyps[ev]['depth_km']} km) to each patch centre, straight line across planes, kernel column order ({','.join(planes)})\n")
        f.write("# generated by assemble_multiplane.py\n")
        f.write("\n".join(f"{v:.3f}" for v in d) + "\n")
    dist_files[ev] = os.path.basename(fn)
    print(f"{ev}: hypocentre cell {pl} ({hix},{hiy}) {'inside' if inside else 'OUTSIDE'}; distances {d.min()/1e3:.2f}-{d.max()/1e3:.2f} km; "
          f"nearest patches " + ", ".join(f"{patches[i]['plane']}({patches[i]['ix']},{patches[i]['iy']}) {d[i]/1e3:.1f} km" for i in np.argsort(d)[:3]))
# default = M7.1
import shutil
shutil.copy(os.path.join(out, dist_files["m71"]), os.path.join(out, "subfault_distances.txt"))

# ---- smoothing graph -------------------------------------------------------------------------------------------------------
idx = {(p["plane"], p["ix"], p["iy"]): p["index"] - 1 for p in patches}
pairs, triplets = [], []
for pt in plane_tab:
    nm, nx, ny = pt["name"], pt["nx"], pt["ny"]
    for iy in range(1, ny + 1):
        for ix in range(1, nx + 1):
            if ix < nx: pairs.append((idx[(nm, ix, iy)], idx[(nm, ix + 1, iy)]))
            if iy < ny: pairs.append((idx[(nm, ix, iy)], idx[(nm, ix, iy + 1)]))
            if ix + 2 <= nx: triplets.append((idx[(nm, ix, iy)], idx[(nm, ix + 1, iy)], idx[(nm, ix + 2, iy)]))
            if iy + 2 <= ny: triplets.append((idx[(nm, ix, iy)], idx[(nm, ix, iy + 1)], idx[(nm, ix, iy + 2)]))
junction_info = []
for j in [s for s in a.junctions.split(",") if s]:
    pa, pb = j.split(":")
    ma, mb = pmeta[pa], pmeta[pb]
    assert ma["ny"] == mb["ny"], "junction planes need the same number of rows"
    # which ends touch: the pair of end columns with the smallest distance in row 1
    best = None
    for ea in (1, ma["nx"]):
        for eb in (1, mb["nx"]):
            d = np.linalg.norm(X[idx[(pa, ea, 1)]] - X[idx[(pb, eb, 1)]])
            if best is None or d < best[0]: best = (d, ea, eb)
    d, ea, eb = best
    dx_m = 1e3 * float(ma["dx_km"])
    assert d <= 1.3 * dx_m, f"junction {j}: nearest ends are {d/1e3:.2f} km apart (> 1.3 x {dx_m/1e3} km)"
    sa_ = 1 if ea == 1 else -1       # step into plane a away from the junction
    sb_ = 1 if eb == 1 else -1
    for iy in range(1, ma["ny"] + 1):
        ia, ib = idx[(pa, ea, iy)], idx[(pb, eb, iy)]
        pairs.append((ia, ib))
        if 1 <= ea + sa_ <= ma["nx"]: triplets.append((idx[(pa, ea + sa_, iy)], ia, ib))
        if 1 <= eb + sb_ <= mb["nx"]: triplets.append((ia, ib, idx[(pb, eb + sb_, iy)]))
    junction_info.append(dict(planes=[pa, pb], end_ix=[ea, eb], end_distance_row1_m=round(d, 1), rows=ma["ny"]))
    print(f"junction {pa}(ix {ea}) - {pb}(ix {eb}): ends {d/1e3:.2f} km apart in row 1, {ma['ny']} pairs added")
pairs = sorted(set(tuple(sorted(p)) for p in pairs))
n_nb = np.zeros(n_p, int)
for i, j in pairs:
    n_nb[i] += 1; n_nb[j] += 1
missing = (4 - n_nb).clip(min=0)
json.dump(dict(description="smoothing graph for the multi-plane inversion: pairs = first-order neighbour differences (slip and rupture velocity); missing = number of absent grid neighbours per patch, each counted as a zero-slip neighbour (slip term only); triplets = second-order differences along grid lines (rupture velocity)",
               n_patches=n_p, pairs=[list(map(int, p)) for p in pairs], missing=missing.tolist(), triplets=[list(map(int, t)) for t in triplets], junctions=junction_info),
          open(os.path.join(out, "neighbours.json"), "w"))
print(f"graph: {len(pairs)} pairs, {int(missing.sum())} zero-padding terms, {len(triplets)} second-order triplets")

# ---- fault_model.txt ----------------------------------------------------------------------------------------------------
hdr = [f"# Ridgecrest 2019 multi-plane patch table for sa_inversion_heatbath_GPU_MPI_v2.py: planes {', '.join(planes)} (kernel column order)",
       f"# {n_p} patches of 2.5 x 2.5 km; inside each plane index = offset + (iy-1)*nx + ix; plane offsets (0-based): " + ", ".join(f"{t['name']} {t['patch_offset_0based']} ({t['nx']}x{t['ny']})" for t in plane_tab),
       f"# source: hercules_gf/build/subfaults.csv (make_reciprocity_cases.py --planes planes_ridgecrest.json), kernels assemble_gf.py --plane + assemble_multiplane.py",
       f"# strike_deg: {plane_tab[0]['strike_deg']:.1f}   (first plane only; per-patch strike/dip in columns 13-14)",
       f"# dip_deg: {plane_tab[0]['dip_deg']:.1f}",
       f"# hypocentre M7.1: ellf_se cell ({pmeta['ellf_se']['hypo_ix']}, {pmeta['ellf_se']['hypo_iy']}) = patch {[p['index'] for p in patches if p['plane']=='ellf_se' and p['ix']==pmeta['ellf_se']['hypo_ix'] and p['iy']==pmeta['ellf_se']['hypo_iy']][0]}; "
       f"M6.4: sllf cell ({pmeta['sllf']['hypo_ix']}, {pmeta['sllf']['hypo_iy']}) = patch {[p['index'] for p in patches if p['plane']=='sllf' and p['ix']==pmeta['sllf']['hypo_ix'] and p['iy']==pmeta['sllf']['hypo_iy']][0]}",
       f"# rake priors: " + ", ".join(f"{t['name']} {t['rake_prior_deg']:.0f}" for t in plane_tab) + " (rake 0 = left-lateral, 180 = right-lateral, 90 = reverse)",
       "# depth = patch centre depth below sea level [km]; the inversion reads skiprows=14, usecols=(1,2,3) -> lon, lat, depth and columns 12-14 for plane_id, strike, dip",
       "# slip/rake/time columns are zero (no reference model on this parameterisation)",
       "# columns:",
       "# index  lon  lat  depth_km  ix  iy  slip_m  rake_deg  t_rup_s  t_rise_s  t_fall_s  plane_id  strike_deg  dip_deg",
       "#", "#", "#"]
assert len(hdr) == 14
with open(os.path.join(out, "fault_model.txt"), "w") as f:
    f.write("\n".join(hdr) + "\n")
    for p in patches:
        f.write(f"{p['index']:4d} {p['lon']:.6f} {p['lat']:.6f} {p['depth_km']:.6f} {p['ix']:3d} {p['iy']:3d} 0.000000 {p['rake_prior']:.4f} 0.0000 0.0000 0.0000 {p['plane_id']:2d} {p['strike']:.2f} {p['dip']:.2f}\n")
# patch table with everything (csv)
with open(os.path.join(out, "patches.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(patches[0].keys())); w.writeheader(); w.writerows(patches)

# ---- matrix ---------------------------------------------------------------------------------------------------------------
print("concatenating kernel columns ...", flush=True)
G_all = np.concatenate([np.asarray(m) for m in mats], axis=1).astype(a.dtype, copy=False)
assert G_all.shape == (mats[0].shape[0], 2 * n_p)
np.save(os.path.join(out, "green_functions_matrix_1hz.npy"), G_all)
np.save(os.path.join(out, "mu_area.npy"), mu_area)
np.save(os.path.join(out, "usable_patch_mask.npy"), usable)
zero_cols = [i + 1 for i in range(n_p) if not usable[i]]
man = dict(man0)
man.update(dict(matrix="green_functions_matrix_1hz.npy", shape=list(G_all.shape), dtype=str(G_all.dtype), n_subfaults=n_p, n_usable_subfaults=int(usable.sum()),
                plane="all", planes=plane_tab, column_order="planes in order (" + ",".join(planes) + "), inside a plane (iy-1)*nx + (ix-1); 2*patch + mechanism (0 = strike-slip rake 0, 1 = dip-slip rake 90); unit slip ramp",
                subfault_grid=dict(note="multi-plane: see planes[].patch_offset_0based / nx / ny; neighbours.json holds the smoothing graph", nx_along_strike=None, ny_down_dip=None),
                zero_columns_subfaults_1based=zero_cols, distance_files=dist_files, fault_model="fault_model.txt (14 header lines; columns index lon lat depth_km ix iy slip rake t_rup t_rise t_fall plane_id strike dip)",
                neighbours="neighbours.json", hypocentres=hyps, generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), source_planes_generated_utc=man0.get("generated_utc")))
man.pop("plane_meta", None)
json.dump(man, open(os.path.join(out, "kernel_manifest.json"), "w"), indent=2)
print(f"wrote {out}: matrix {G_all.shape} {G_all.dtype} ({G_all.nbytes/1e9:.2f} GB), mu_area {mu_area.min():.3g}-{mu_area.max():.3g} N m/m (mu {mu_area.min()/6.25e6:.3g}-{mu_area.max()/6.25e6:.3g} Pa), "
      f"{len(zero_cols)} unusable patches, fault_model.txt, patches.csv, neighbours.json, {', '.join(dist_files.values())}")
