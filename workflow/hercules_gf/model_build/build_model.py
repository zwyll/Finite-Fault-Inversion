#!/usr/bin/env python3
"""
Build the Hercules 3-D material files (x,y,z,index,vs,vp,rho .in) and
topography.in for the Hualien domain ON THE SOLVER'S OWN NODE GRID.

Replaces the MATLAB builder (lat/lon-linear grid, ETOPO1) with:
  1. node lat/lon from the inverse of WGS84 UTM zone 51, exactly the mapping
     Hercules (PROJ build) applies to stations and sources: X = northing offset,
     Y = easting offset from the projected origin (22.5 N, 120.8 E);
  2. topography and land/sea from BLOCK STATISTICS of the 3 arc-second DEM
     (GMT @earth_relief_03s = SRTM on land, SRTM15+ bathymetry at sea) over
     each 500 m cell of the UTM grid: a node is land when at least half of its
     ~30 DEM pixels are above 0 m; height = mean of the positive pixels
     (>= 1 m); water depth = mean of the negative pixels (>= 100 m).  The GSHHG
     coastline was tried first but runs ~300 m landward of the SRTM shoreline
     here (it puts the Hualien weather station F019 350 m offshore).
     --force-land-at <stations csv>: the four corner nodes of the cell that
     contains a selected station are forced to land, because Hercules
     interpolates the material bilinearly between those four columns and the
     stations are known to stand on land (every flip is logged);
  3. Huang et al. (2014) tomography (HUANG2014.txt: lon, lat, dep[km], vp, ..,
     vs, ..) interpolated linearly in lon, lat and depth; density from Brocher
     (2005) eq. 1 with Vp clamped to 1.5-8.5 km/s (as before);
  4. node depths are kept RELATIVE TO SEA LEVEL for land and sea columns:
     land column = [surface .. sea level]: value of the 0 km node, then the
     sea-level depth list shifted by the height; sea column = water down to
     the seabed, then the tomography at its sea-level depths from the seabed on;
  5. the above-sea-level layer takes the 0 km node (the -5 km node of the
     tomography is its top boundary node, 94 % of it is a uniform 1.736 km/s);
  7. --min-vpvs (default 1.5): where the tomography gives Vp/Vs below it
     (0.6 % of the samples, down to 1.13, mostly a high-Vs artefact under the
     Central Range) Vs is lowered to Vp/1.5; Hercules' BKT2 setup rejects
     Vp/Vs <= 1.155 (negative bulk modulus);
  6. depth list to 100 km (the domain is 97.5 km deep); between the tomography
     nodes (0, 0.5, 3, 6, 10, 15, ..., 100 km) sub-layers at 1 km (to 10 km) and
     2.5 km (to 30 km) render the linear depth interpolation, because Hercules
     holds one value per layer (--no-sublayers restores node-only layers).
Format identical to the original files (one value per line, header count;
column id = numPointX*iy + ix with ix = north index, iy = east index; rho in
g/cm^3, which Hercules multiplies by 1000; topography north index slow, east
fast).  Writes build_provenance.json and, if possible, model_overview.png.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model_frame"))
from fit_model_frame import utm_forward_np  # noqa: E402


def utm_inverse(xg, yg, lat0, lon0, zone, n_iter=8):
    e0, n0 = utm_forward_np(np.array([lat0]), np.array([lon0]), zone)
    e0, n0 = float(e0[0]), float(n0[0])
    a = 6366000.0
    lat = lat0 + np.degrees(xg / a)
    lon = lon0 + np.degrees(yg / (a * np.cos(np.radians(lat))))
    for _ in range(n_iter):
        e, n = utm_forward_np(lat, lon, zone)
        lat = lat + np.degrees((n0 + xg - n) / a)
        lon = lon + np.degrees((e0 + yg - e) / (a * np.cos(np.radians(lat))))
    e, n = utm_forward_np(lat, lon, zone)
    return lat, lon, float(np.max(np.hypot(n0 + xg - n, e0 + yg - e))), e0, n0


def read_huang(path):
    with open(path) as f:
        head = f.readline().split()
        nx, ny, nz = int(head[1]), int(head[2]), int(head[3])
        names = f.readline().split()
    data = np.loadtxt(path, skiprows=2)
    if data.shape != (nx * ny * nz, len(names)):
        raise SystemExit(f"HUANG2014: expected {nx*ny*nz} x {len(names)}, got {data.shape}")
    col = {n: i for i, n in enumerate(names)}
    lon_u = np.unique(data[:, col["lon"]]); lat_u = np.unique(data[:, col["lat"]]); dep_u = np.unique(data[:, col["dep"]])
    if (len(lon_u), len(lat_u), len(dep_u)) != (nx, ny, nz):
        raise SystemExit("HUANG2014 axes are not a regular grid")
    il = np.searchsorted(lon_u, data[:, col["lon"]]); ia = np.searchsorted(lat_u, data[:, col["lat"]]); idp = np.searchsorted(dep_u, data[:, col["dep"]])
    vp = np.full((nx, ny, nz), np.nan); vs = np.full((nx, ny, nz), np.nan)
    vp[il, ia, idp] = data[:, col["vp"]]; vs[il, ia, idp] = data[:, col["vs"]]
    if np.isnan(vp).any() or np.isnan(vs).any():
        raise SystemExit("HUANG2014 grid has holes")
    return lon_u, lat_u, dep_u, vp, vs


def brocher_rho(vp_kms):
    v = np.clip(vp_kms, 1.5, 8.5)
    return 1.6612 * v - 0.4721 * v**2 + 0.0671 * v**3 - 0.0043 * v**4 + 0.000106 * v**5


def depth_list_m(sublayers):
    nodes = [0, 0.5, 3, 6, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 80, 90, 100]
    if not sublayers:
        return np.array(nodes) * 1000.0
    # v2 (2026-11-06): 100 m sub-layers in the top kilometre so the tomography's surface-to-0.5 km gradient is
    # sampled instead of becoming a uniform 500 m slab (which rang at ~0.4 Hz under the Hualien plain).
    d = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] + list(range(1, 11)) + [12.5, 15, 17.5, 20, 22.5, 25, 27.5, 30] + list(range(35, 101, 5))
    assert all(n in d for n in nodes)
    return np.array(d) * 1000.0


def write_column_file(path, chunks, fmt):
    total = sum(len(c) for c in chunks)
    with open(path, "w") as f:
        f.write(f"{total}\n")
        for c in chunks:
            np.savetxt(f, np.asarray(c), fmt=fmt)
    return total


def overview(dst, args, xg, yg, land, height, vs_surface, zone, e0, n0, region):
    """Two-panel PNG: topography.in and land surface Vs, with coastline, stations, receivers (best effort)."""
    import csv
    import pygmt
    w, e, s, n = region
    try:
        fig = pygmt.Figure()
        reg = [0, args.len_east / 1e3, 0, args.len_north / 1e3]
        proj = "X7c/14c"
        gt = pygmt.xyz2grd(data=np.column_stack([yg / 1e3, xg / 1e3, height]), region=reg, spacing=args.spacing / 1e3)
        vsurf = np.where(land, vs_surface, np.nan)
        gv = pygmt.xyz2grd(data=np.column_stack([yg / 1e3, xg / 1e3, vsurf]), region=reg, spacing=args.spacing / 1e3)
        coast = subprocess.run(["gmt", "pscoast", f"-R{w}/{e}/{s}/{n}", "-Df", "-M", "-W"], capture_output=True, text=True, check=True).stdout
        segs, cur = [], []
        for line in coast.splitlines():
            if line.startswith(">"):
                if cur: segs.append(cur); cur = []
            elif line.strip() and not line.startswith("#"):
                lo_, la_ = map(float, line.split()[:2]); cur.append((la_, lo_))
        if cur: segs.append(cur)
        def to_xy(latlon):
            a = np.array(latlon); ee, nn = utm_forward_np(a[:, 0], a[:, 1], zone); return (ee - e0) / 1e3, (nn - n0) / 1e3
        for panel, (grid, cmap, series, title) in enumerate([(gt, "geo", [0, 3500], "topography_m"), (gv, "roma", [300, 3500], "surface_Vs_m_s")]):
            if panel: fig.shift_origin(xshift="9.5c")
            pygmt.makecpt(cmap=cmap, series=series, reverse=(cmap == "roma"))
            fig.basemap(region=reg, projection=proj, frame=["af", f"+t{title}"])
            fig.grdimage(grid=grid, projection=proj, region=reg, nan_transparent=True)
            for sgm in segs:
                if len(sgm) > 1:
                    cx, cy = to_xy(sgm); fig.plot(x=cx, y=cy, pen="0.4p,black")
            if args.receivers_csv:
                rr = list(csv.DictReader(open(args.receivers_csv)))
                fig.plot(x=[float(r["y_east_m"]) / 1e3 for r in rr], y=[float(r["x_north_m"]) / 1e3 for r in rr], style="s0.12c", fill="white", pen="0.3p,black")
            if args.stations_csv:
                ss = [r for r in csv.DictReader(open(args.stations_csv)) if r.get("selected") == "True"]
                sx, sy = to_xy([(float(r["lat"]), float(r["lon"])) for r in ss])
                fig.plot(x=sx, y=sy, style="t0.22c", fill="red", pen="0.3p,black")
            fig.colorbar(frame="af")
        fig.savefig(str(dst / "model_overview.png"), dpi=150)
        print("wrote model_overview.png")
    except Exception as ex:  # figure is optional
        print("overview figure skipped:", repr(ex))


def figure_from_files(args):
    """Re-draw the overview from an existing --dst (no rebuild)."""
    dst = Path(args.dst)
    prov = json.loads((dst / "build_provenance.json").read_text())
    zone = prov["frame"]["utm_zone"]; e0, n0 = prov["frame"]["origin_easting_northing"]
    lm = np.loadtxt(dst / "landmask.txt")
    xg, yg, land = lm[:, 0], lm[:, 1], lm[:, 2] > 0.5
    nx = prov["grid"]["nx_north"]; ny = prov["grid"]["ny_east"]
    H = np.loadtxt(dst / "topography" / "topography.in")[1:].reshape(nx, ny)
    ix = (xg / args.spacing).round().astype(int); iy = (yg / args.spacing).round().astype(int)
    starts = np.loadtxt(dst / "materialfiles" / "index.in", skiprows=1).astype(int)
    vs = np.loadtxt(dst / "materialfiles" / "vs.in", skiprows=1)
    vs_surface = np.where(land, vs[np.minimum(starts + 1, len(vs) - 1)], 0.0)   # layer 2 = 0 km node on land
    w, e, s, n = (float(v) for v in args.dem_region.split("/"))
    overview(dst, args, xg, yg, land, H[ix, iy], vs_surface, zone, e0, n0, (w, e, s, n))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--huang", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--lat0", type=float, default=22.5)
    ap.add_argument("--lon0", type=float, default=120.8)
    ap.add_argument("--len-north", type=float, default=240000.0)
    ap.add_argument("--len-east", type=float, default=120000.0)
    ap.add_argument("--spacing", type=float, default=500.0)
    ap.add_argument("--min-land-m", type=float, default=1.0)
    ap.add_argument("--min-water-m", type=float, default=100.0)
    ap.add_argument("--no-sublayers", action="store_true")
    ap.add_argument("--dem-region", default="120.55/122.5/22.3/24.95")
    ap.add_argument("--dem-res", default="03s", help="GMT earth_relief resolution for the block statistics")
    ap.add_argument("--force-land-at", default=None, help="stations_all.csv: force the 4 cell-corner nodes of selected stations to land")
    ap.add_argument("--min-vpvs", type=float, default=1.5, help="floor on Vp/Vs, applied by lowering Vs (0 = off)")
    ap.add_argument("--stations-csv", default=None, help="stations_all.csv for the overview figure")
    ap.add_argument("--receivers-csv", default=None, help="receivers.csv for the overview figure")
    ap.add_argument("--figure-only", action="store_true", help="only redraw model_overview.png from an existing --dst")
    args = ap.parse_args()
    t0 = time.time()
    if args.figure_only:
        figure_from_files(args); return
    dst = Path(args.dst)
    (dst / "materialfiles").mkdir(parents=True, exist_ok=True)
    (dst / "topography").mkdir(parents=True, exist_ok=True)

    # ---- node grid in the solver frame (column id = nx*iy + ix) -------------
    so = args.spacing
    nx = int(round(args.len_north / so)) + 1
    ny = int(round(args.len_east / so)) + 1
    xs = np.arange(nx) * so
    ys = np.arange(ny) * so
    ids = np.arange(nx * ny)
    ix = ids % nx
    iy = ids // nx
    xg, yg = xs[ix], ys[iy]
    zone = int(math.floor((args.lon0 + 180.0) / 6.0)) + 1
    lat, lon, inv_err, e0, n0 = utm_inverse(xg, yg, args.lat0, args.lon0, zone)
    print(f"nodes {nx} x {ny}; UTM zone {zone}; origin E {e0:.3f} N {n0:.3f}; inverse error {inv_err:.2e} m")

    # ---- DEM block statistics on the UTM cells ------------------------------
    import pygmt
    w, e, s, n = (float(v) for v in args.dem_region.split("/"))
    dem = pygmt.datasets.load_earth_relief(resolution=args.dem_res, region=[w, e, s, n])
    LON, LAT = np.meshgrid(dem.lon.values, dem.lat.values)
    zpix = dem.values.astype(float).ravel()
    pe, pn = utm_forward_np(LAT.ravel(), LON.ravel(), zone)
    del LON, LAT
    px, py = pn - n0, pe - e0
    cix = np.rint(px / so).astype(int); ciy = np.rint(py / so).astype(int)
    inside = (cix >= 0) & (cix < nx) & (ciy >= 0) & (ciy < ny) & np.isfinite(zpix)
    cell = (ciy * nx + cix)[inside]; zc = zpix[inside]
    N = nx * ny
    n_all = np.bincount(cell, minlength=N)
    pos = zc > 0.0
    n_pos = np.bincount(cell[pos], minlength=N)
    s_pos = np.bincount(cell[pos], weights=zc[pos], minlength=N)
    s_neg = np.bincount(cell[~pos], weights=zc[~pos], minlength=N)
    n_neg = n_all - n_pos
    if (n_all == 0).any():
        raise SystemExit(f"{int((n_all == 0).sum())} cells without DEM pixels; use a finer --dem-res")
    land = n_pos >= 0.5 * n_all
    mean_pos = np.where(n_pos > 0, s_pos / np.maximum(n_pos, 1), 0.0)
    mean_neg = np.where(n_neg > 0, s_neg / np.maximum(n_neg, 1), 0.0)
    height = np.where(land, np.maximum(mean_pos, args.min_land_m), 0.0)
    water = np.where(land, 0.0, np.maximum(-mean_neg, args.min_water_m))
    h_dem = np.where(n_all > 0, (s_pos + s_neg) / n_all, np.nan)           # cell-mean DEM, for the record
    print(f"DEM {args.dem_res}: {len(zc)} pixels in the domain, {n_all.min()}-{n_all.max()} per cell; "
          f"land nodes {land.sum()} ({100*land.mean():.1f} %), sea nodes {(~land).sum()}; "
          f"land cells with mean height < {args.min_land_m} m: {int((land & (mean_pos < args.min_land_m)).sum())}; "
          f"sea cells shallower than {args.min_water_m} m: {int((~land & (-mean_neg < args.min_water_m)).sum())}; "
          f"max water depth {water.max():.0f} m; max height {height.max():.0f} m")

    forced = []
    if args.force_land_at:
        import csv
        for r in csv.DictReader(open(args.force_land_at)):
            if r.get("selected") != "True":
                continue
            sx, sy = float(r["x_north_m"]), float(r["y_east_m"])
            fx, fy = int(math.floor(sx / so)), int(math.floor(sy / so))          # Hercules: floor -> 4 corners
            for cx_, cy_ in ((fx, fy), (fx + 1, fy), (fx, fy + 1), (fx + 1, fy + 1)):
                k = cy_ * nx + cx_
                if 0 <= cx_ < nx and 0 <= cy_ < ny and not land[k]:
                    land[k] = True
                    height[k] = max(mean_pos[k], args.min_land_m); water[k] = 0.0
                    forced.append({"station": r["name"], "node": int(k), "x_north_m": float(xs[cx_]), "y_east_m": float(ys[cy_]),
                                   "land_fraction": round(float(n_pos[k] / n_all[k]), 3), "height_m": float(height[k])})
        print(f"forced to land for stations: {len(forced)} nodes for "
              f"{len(set(f['station'] for f in forced))} stations: "
              + ", ".join(sorted(set(f['station'] for f in forced))))

    # ---- tomography ----------------------------------------------------------
    lon_u, lat_u, dep_u, vp3, vs3 = read_huang(args.huang)
    if not (lon_u[0] <= lon.min() and lon.max() <= lon_u[-1] and lat_u[0] <= lat.min() and lat.max() <= lat_u[-1]):
        raise SystemExit("domain not covered by HUANG2014")
    F_vp = RegularGridInterpolator((lon_u, lat_u, dep_u), vp3, method="linear", bounds_error=True)
    F_vs = RegularGridInterpolator((lon_u, lat_u, dep_u), vs3, method="linear", bounds_error=True)
    D = depth_list_m(not args.no_sublayers)              # sea-level depths, m
    Dk = D / 1000.0
    q = np.column_stack([np.repeat(lon, len(D)), np.repeat(lat, len(D)), np.tile(Dk, N)])
    VP = F_vp(q).reshape(N, len(D)) * 1000.0           # m/s
    VS = F_vs(q).reshape(N, len(D)) * 1000.0
    RHO = brocher_rho(VP / 1000.0)                      # g/cm^3
    # value at the seabed for sea nodes (sea-level depth = water depth)
    sea = ~land
    qs = np.column_stack([lon[sea], lat[sea], water[sea] / 1000.0])
    VPs = F_vp(qs) * 1000.0; VSs = F_vs(qs) * 1000.0
    n_floor = 0
    if args.min_vpvs > 0:
        low = VP / VS < args.min_vpvs; n_floor = int(low.sum())
        VS = np.where(low, VP / args.min_vpvs, VS)
        lows = VPs / VSs < args.min_vpvs; n_floor += int(lows.sum())
        VSs = np.where(lows, VPs / args.min_vpvs, VSs)
        print(f"Vp/Vs floor {args.min_vpvs}: Vs lowered at {n_floor} samples")
    RHOs = brocher_rho(VPs / 1000.0)
    print(f"tomography sampled: land-surface Vs {VS[land, 0].min():.0f}-{VS[land, 0].max():.0f} m/s, "
          f"nodes with surface Vs < 400: {int((VS[land, 0] < 400).sum())}, < 600: {int((VS[land, 0] < 600).sum())}; "
          f"Vp/Vs {np.nanmin(VP/VS):.2f}-{np.nanmax(VP/VS):.2f}")

    # ---- assemble columns -----------------------------------------------------
    z_chunks, vs_chunks, vp_chunks, rho_chunks, starts = [], [], [], [], []
    total = 0
    sea_pos = np.full(N, -1); sea_pos[np.where(sea)[0]] = np.arange(sea.sum())
    nlay = np.zeros(N, dtype=int)
    for k in range(N):
        if land[k]:
            h = height[k]
            z = np.concatenate([[0.0], h + D])
            vs = np.concatenate([[VS[k, 0]], VS[k]]); vp = np.concatenate([[VP[k, 0]], VP[k]]); rho = np.concatenate([[RHO[k, 0]], RHO[k]])
        else:
            wd = water[k]; j = sea_pos[k]
            below = D > wd
            z = np.concatenate([[0.0, wd], D[below]])
            vs = np.concatenate([[0.0, VSs[j]], VS[k, below]])
            vp = np.concatenate([[1500.0, VPs[j]], VP[k, below]])
            rho = np.concatenate([[1.0, RHOs[j]], RHO[k, below]])
        if np.any(np.diff(z) <= 0):
            raise SystemExit(f"non-increasing depths in column {k}")
        starts.append(total); total += len(z); nlay[k] = len(z)
        z_chunks.append(z); vs_chunks.append(vs); vp_chunks.append(vp); rho_chunks.append(rho)
    print(f"columns {N}, layers per column {nlay.min()}-{nlay.max()}, total values {total}")

    # ---- write -----------------------------------------------------------------
    m = dst / "materialfiles"
    np.savetxt(m / "x.in", xs, fmt="%.1f", header=str(nx), comments="")
    np.savetxt(m / "y.in", ys, fmt="%.1f", header=str(ny), comments="")
    np.savetxt(m / "index.in", np.array(starts), fmt="%d", header=str(N), comments="")
    write_column_file(m / "z.in", z_chunks, "%.1f")
    write_column_file(m / "vs.in", vs_chunks, "%.3f")
    write_column_file(m / "vp.in", vp_chunks, "%.3f")
    write_column_file(m / "rho.in", rho_chunks, "%.3f")
    H = np.zeros((nx, ny)); H[ix, iy] = height          # [north, east]
    with open(dst / "topography" / "topography.in", "w") as f:
        f.write(f"{so:.1f}\n")
        np.savetxt(f, H.ravel(), fmt="%.1f")            # north slow, east fast
    np.savetxt(dst / "landmask.txt", np.column_stack([xg, yg, land.astype(int), h_dem]), fmt="%.0f %.0f %d %.1f",
               header="x_north_m y_east_m land dem_m (node order = column id)", comments="# ")

    corners = {}
    for name, (cx, cy) in {"SW": (0, 0), "SE": (0, args.len_east), "NW": (args.len_north, 0), "NE": (args.len_north, args.len_east)}.items():
        la, lo, _, _, _ = utm_inverse(np.array([cx]), np.array([cy]), args.lat0, args.lon0, zone)
        corners[name] = [float(la[0]), float(lo[0])]
    prov = {
        "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script": "build_model.py", "huang": str(Path(args.huang).resolve()),
        "dem": f"GMT @earth_relief_{args.dem_res} pixel grid, block statistics per 500 m UTM cell (land = >=50 % pixels > 0; height = mean positive, water = -mean negative)",
        "forced_land_nodes": forced, "min_vpvs": args.min_vpvs, "vs_lowered_samples": n_floor,
        "frame": {"utm_zone": zone, "origin_lat_lon": [args.lat0, args.lon0], "origin_easting_northing": [e0, n0],
                  "corner_lat_lon": corners, "inverse_max_error_m": inv_err},
        "grid": {"nx_north": nx, "ny_east": ny, "spacing_m": so},
        "depth_list_below_sea_level_m": D.tolist(), "sublayers": not args.no_sublayers,
        "min_land_m": args.min_land_m, "min_water_m": args.min_water_m,
        "stats": {"land_nodes": int(land.sum()), "sea_nodes": int(sea.sum()),
                  "land_cells_height_clamped": int((land & (mean_pos < args.min_land_m)).sum()), "sea_cells_water_clamped": int((~land & (-mean_neg < args.min_water_m)).sum()),
                  "max_height_m": float(height.max()), "max_water_m": float(water.max()),
                  "land_surface_vs_min_max": [float(VS[land, 0].min()), float(VS[land, 0].max())],
                  "land_surface_vs_lt400": int((VS[land, 0] < 400).sum()), "land_surface_vs_lt600": int((VS[land, 0] < 600).sum()),
                  "layers_min_max": [int(nlay.min()), int(nlay.max())], "total_values": int(total)},
        "density": "Brocher 2005 eq.1, Vp clamped 1.5-8.5 km/s, g/cm^3", "water": {"vs": 0.0, "vp": 1500.0, "rho": 1.0},
        "runtime_s": round(time.time() - t0, 1),
    }
    (dst / "build_provenance.json").write_text(json.dumps(prov, indent=1))
    print(json.dumps(prov["stats"], indent=1))

    overview(dst, args, xg, yg, land, height, VS[:, 0], zone, e0, n0, (w, e, s, n))
    print(f"done in {time.time()-t0:.0f} s -> {dst}")


if __name__ == "__main__":
    main()
