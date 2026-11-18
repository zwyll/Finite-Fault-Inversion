#!/usr/bin/env python3
"""
Hercules RECIPROCITY Green's-function cases for the 2019 Ridgecrest sequence (M6.4 + M7.1), rotated domain.
Adapted 2026-11-09 from the Hualien 2024 generator: the domain may have region_azimuth_leftface_deg != 0
(Hercules horizontal_frame.h: x = c*N + s*E, y = -s*N + c*E, azimuth clockwise from grid north), the receiver
planes come from a JSON file only (--param is optional), and the SRFH validation patch is named as plane:ix,iy.

Reciprocity (Hercules doc/reciprocity_workflow.md, Eisner & Clayton 2001):
the 6-component strain at a fault patch caused by a unit body force in
direction k at a seismic station equals the station displacement component
k caused by a unit moment tensor at the patch.  Hence

    3 FORCE runs per station  ->  strain kernels for ALL patches, any rake.

One Hercules case = one station x one force direction:
  * type_of_source = force, amplitude --force-n (default 1e12 N) along solver
    X (grid north), Y (grid east) or Z (down), at the station, depth 0
    (= free surface; Hercules adds the local topography itself);
  * forcefunction.in = held 0 -> 1 linear ramp over exactly ONE station-output
    interval (0.015 s = 5 solver steps of 0.003 s).  With this "ramp-step"
    kernel a piecewise-linear slip history sampled at 0.015 s is reproduced
    EXACTLY by summing shifted kernels times slip increments (no
    deconvolution), which is what assemble_gf.py does;
  * output stations = the USGS subfault centres, print_station_strains = yes
    (columns: t, uX, uY, uZ, Eps_XX, Eps_YY, Eps_ZZ, Eps_XY, Eps_YZ, Eps_XZ;
    tensor strain, X north / Y east / Z down).
A final SRFH validation case (1 m slip on one USGS patch, same ramp STF,
receivers = the stations, displacement + velocity output) allows a direct
check of the reciprocal kernels before any inversion.

Depth convention (psolve.cc read_stations_info, quakesource.cc): with
include_topography = yes Hercules ADDS the local surface elevation to every
station depth (there is no station depth-reference option).  USGS depths are
below sea level, so for the RECEIVERS this script writes
    depth_input = depth_below_sea_level + topography_height(x, y)
with the height interpolated bilinearly from topography.in exactly as
topography.cc:topo_surface_z does; the solver Z is then
topographybase_zcoord + depth_below_sea_level, which check_case.py verifies
against station_mediums.txt.  The SRFH validation SOURCE instead uses
    srfh_depth_reference = sea_level
(Horizon build, doc "SRFH source depth reference": Z = depth + topobase) with
the USGS depth written unchanged to coords.in, so the source position does not
depend on our topography interpolation.

Patches are dropped (and reported) if they fall outside the domain box or if
the 3-D material model has water (Vs = 0) at the patch position: strain is
only written at elastic receivers.

Pure standard library; no numpy.
"""
import argparse
import csv
import json
import math
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------
# UTM forward transform (WGS84, Snyder 1987 series). Hercules uses PROJ
# +proj=utm +zone=Z +ellps=WGS84; validated against PROJ 9.8.1 to ~1 mm.
# ----------------------------------------------------------------------------
def utm_zone(lat, lon):
    return int(math.floor((lon + 180.0) / 6.0)) + 1


def utm_forward(lat_deg, lon_deg, zone):
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sl, cl, tl = math.sin(lat), math.cos(lat), math.tan(lat)
    N = a / math.sqrt(1.0 - e2 * sl * sl)
    T = tl * tl
    C = ep2 * cl * cl
    A = cl * (lon - lon0)
    M = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * lat
             - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * math.sin(2 * lat)
             + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * math.sin(4 * lat)
             - (35 * e2 ** 3 / 3072) * math.sin(6 * lat))
    east = k0 * N * (A + (1 - T + C) * A ** 3 / 6
                     + (5 - 18 * T + T * T + 72 * C - 58 * ep2) * A ** 5 / 120) + 500000.0
    north = k0 * (M + N * tl * (A * A / 2 + (5 - T + 9 * C + 4 * C * C) * A ** 4 / 24
                                + (61 - 58 * T + T * T + 600 * C - 330 * ep2) * A ** 6 / 720))
    return east, north


class Domain:
    """Hercules domain frame (horizontal_frame.h): N/E = UTM offsets from the origin corner; x = c*N + s*E,
    y = -s*N + c*E with the azimuth (region_azimuth_leftface_deg) clockwise from grid north, so the local X axis
    (region_length_north_m) points along the azimuth and Y along azimuth + 90."""

    def __init__(self, lat0, lon0, len_north, len_east, depth_deep, topo_base, azimuth=0.0):
        self.azimuth = azimuth
        th = math.radians(azimuth)
        self.c, self.s = math.cos(th), math.sin(th)
        self.lat0, self.lon0 = lat0, lon0
        self.zone = utm_zone(lat0, lon0)
        self.e0, self.n0 = utm_forward(lat0, lon0, self.zone)
        self.len_north, self.len_east = len_north, len_east
        self.depth_deep, self.topo_base = depth_deep, topo_base

    def ne(self, lat, lon):
        e, n = utm_forward(lat, lon, self.zone)
        return n - self.n0, e - self.e0  # UTM north/east offsets from the origin

    def xy(self, lat, lon):
        N, E = self.ne(lat, lon)
        return self.c * N + self.s * E, -self.s * N + self.c * E  # (x along azimuth, y along azimuth + 90)

    def parent(self, x, y):
        return self.c * x - self.s * y, self.s * x + self.c * y  # (N, E)

    def convergence_deg(self, lat, lon):
        """Azimuth of TRUE north in the solver frame, clockwise from grid north,
        computed exactly as geometrics.cc:compute_domain_strike (0.1 deg step).
        Hercules' effective strike = geographic strike + this angle."""
        x0, y0 = self.xy(lat, lon)
        x1, y1 = self.xy(lat + 0.1, lon)
        return math.degrees(math.atan2(y1 - y0, x1 - x0))

    def inside(self, x, y, z):
        return 0.0 <= x <= self.len_north and 0.0 <= y <= self.len_east and 0.0 <= z <= self.depth_deep

    def lateral_margin(self, x, y):
        return min(x, self.len_north - x, y, self.len_east - y)


# ----------------------------------------------------------------------------
# topography.in : spacing, then (L_ns/So+1) x (L_ew/So+1) heights, north index
# slow, east index fast (topography.cc: theTopoInfo[np_ew*i + j]).
# ----------------------------------------------------------------------------
class Topo:
    def __init__(self, path, len_north, len_east):
        vals = Path(path).read_text().split()
        self.so = float(vals[0])
        self.h = [float(v) for v in vals[1:]]
        self.np_ns = int(round(len_north / self.so)) + 1
        self.np_ew = int(round(len_east / self.so)) + 1
        if len(self.h) != self.np_ns * self.np_ew:
            raise SystemExit(f"topography.in has {len(self.h)} heights, expected {self.np_ns}x{self.np_ew}")

    def height(self, x, y):
        """Bilinear height above datum, identical arithmetic to topo_surface_z."""
        gx = max(0.0, min(x / self.so, float(self.np_ns - 1)))
        gy = max(0.0, min(y / self.so, float(self.np_ew - 1)))
        i = int(min(math.floor(gx), self.np_ns - 2))
        j = int(min(math.floor(gy), self.np_ew - 2))
        u, v = gx - i, gy - j
        H, ne = self.h, self.np_ew
        h00, h01, h10, h11 = H[ne * i + j], H[ne * i + j + 1], H[ne * (i + 1) + j], H[ne * (i + 1) + j + 1]
        h0 = (1.0 - u) * h00 + u * h10
        h1 = (1.0 - u) * h01 + u * h11
        return (1.0 - v) * h0 + v * h1


# ----------------------------------------------------------------------------
# 3-D material model (materialfiles/{x,y,z,index,vs}.in). Columns are indexed
# numPointX*iy + ix (drm_planewaves.cc); z.in holds layer tops per column.
# Under type_of_etree = sqd the model depth is measured below the LOCAL
# surface, under full it is the fixed solver Z.
# ----------------------------------------------------------------------------
class Material:
    def __init__(self, d, etree_type):
        def arr(name):
            v = Path(d, name).read_text().split()
            n = int(float(v[0]))
            out = [float(t) for t in v[1:]]
            if len(out) != n:
                raise SystemExit(f"{name}: header says {n} values, found {len(out)}")
            return out
        self.xs, self.ys = arr("x.in"), arr("y.in")
        self.start = [int(v) for v in arr("index.in")]
        self.z, self.vs = arr("z.in"), arr("vs.in")
        if len(self.start) != len(self.xs) * len(self.ys) or len(self.z) != len(self.vs):
            raise SystemExit("material grid dimensions inconsistent")
        self.dx = self.xs[1] - self.xs[0]
        self.dy = self.ys[1] - self.ys[0]
        self.etree = etree_type.lower()

    def column(self, ix, iy):
        cid = len(self.xs) * iy + ix
        r0 = self.start[cid]
        r1 = self.start[cid + 1] if cid + 1 < len(self.start) else len(self.z)
        return r0, r1

    def corner_columns(self, x, y):
        ix = int(math.floor((x - self.xs[0]) / self.dx))
        iy = int(math.floor((y - self.ys[0]) / self.dy))
        ix = max(0, min(ix, len(self.xs) - 2))
        iy = max(0, min(iy, len(self.ys) - 2))
        return [(ix, iy), (ix + 1, iy), (ix + 1, iy + 1), (ix, iy + 1)]

    def vs_in_column(self, r0, r1, depth):
        """Layer whose top is the deepest one <= depth (query loop in drm_planewaves.cc)."""
        k_sel = 0
        for k in range(r1 - r0 - 1, -1, -1):
            if depth >= self.z[r0 + k]:
                k_sel = k
                break
        return self.vs[r0 + k_sel]

    def water_bottom(self, r0, r1):
        """Model depth of the first solid layer top below surface water, 0 if dry."""
        if self.vs[r0] > 0.0:
            return 0.0
        for k in range(r1 - r0):
            if self.vs[r0 + k] > 0.0:
                return self.z[r0 + k]
        return math.inf

    def probe(self, x, y, depth_below_surface, z_solver):
        """Return (min corner Vs at the point, max corner water thickness)."""
        q = depth_below_surface if self.etree == "sqd" else z_solver
        vs_min, water_max = math.inf, 0.0
        for ix, iy in self.corner_columns(x, y):
            r0, r1 = self.column(ix, iy)
            vs_min = min(vs_min, self.vs_in_column(r0, r1, q))
            water_max = max(water_max, self.water_bottom(r0, r1))
        return vs_min, water_max


# ----------------------------------------------------------------------------
# Extra receiver planes (v2, 2026-11-06): patches of additional fault planes
# defined in a JSON file (see planes_v2.json), anchored on a hypocentre.
# ----------------------------------------------------------------------------
def frame_to_latlon(dom, x, y):
    """Inverse of Domain.xy: rotate back to UTM north/east offsets, then fixed-point iteration (< 1 mm)."""
    N, E = dom.parent(x, y)
    lat = dom.lat0 + N / 111000.0
    lon = dom.lon0 + E / (111320.0 * math.cos(math.radians(dom.lat0)))
    for _ in range(10):
        N1, E1 = dom.ne(lat, lon)
        lat += (N - N1) / 111000.0
        lon += (E - E1) / (111320.0 * math.cos(math.radians(lat)))
    return lat, lon


def plane_patches(dom, hyp, pl):
    """Patch centres of one extra plane, rows shaped like parse_usgs_param()['subfaults'] (index = (iy-1)*nx + ix).
    ix runs along strike (1 = start of the strike direction), iy down dip (1 = top row). The hypocentre lies at the
    centre of cell (hypo_ix, hypo_iy); with top_edge_depth_km the anchor is slid along the dip line so the top edge
    sits at that depth."""
    phi, delta = math.radians(pl["strike_deg"]), math.radians(pl["dip_deg"])
    sN, sE = math.cos(phi), math.sin(phi)                                            # along strike (north, east)
    dN, dE, dz = -math.cos(delta) * math.sin(phi), math.cos(delta) * math.cos(phi), math.sin(delta)  # down dip (north, east, down)
    sx, sy = dom.c * sN + dom.s * sE, -dom.s * sN + dom.c * sE                       # same vectors in the solver frame
    dxh, dyh = dom.c * dN + dom.s * dE, -dom.s * dN + dom.c * dE
    hx, hy = dom.xy(hyp["lat"], hyp["lon"])
    cx, cy, cz = hx, hy, hyp["depth_km"] * 1e3
    nx, ny, dx, dy = int(pl["nx"]), int(pl["ny"]), pl["dx_km"] * 1e3, pl["dy_km"] * 1e3
    hix, hiy = int(pl["hypo_ix"]), int(pl["hypo_iy"])
    if pl.get("top_edge_depth_km") is not None:
        zc = pl["top_edge_depth_km"] * 1e3 + (hiy - 0.5) * dy * dz
        slide = (zc - cz) / dz
        cx, cy, cz = cx + dxh * slide, cy + dyh * slide, zc
    rows = []
    for iy in range(1, ny + 1):
        for ix in range(1, nx + 1):
            a, b = (ix - hix) * dx, (iy - hiy) * dy
            x, y, z = cx + sx * a + dxh * b, cy + sy * a + dyh * b, cz + dz * b
            lat, lon = frame_to_latlon(dom, x, y)
            rows.append({"index": (iy - 1) * nx + ix, "ix": ix, "iy": iy, "lat": lat, "lon": lon, "depth_km": z / 1e3,
                         "slip_m": 0.0, "rake_deg": float(pl.get("rake_deg", 90.0)), "strike_deg": float(pl["strike_deg"]),
                         "dip_deg": float(pl["dip_deg"]), "t_rup_s": 0.0, "t_rise_s": 0.0, "t_fall_s": 0.0, "moment_Nm": 0.0})
    anchor_lat, anchor_lon = frame_to_latlon(dom, cx, cy)
    meta = {"name": pl["name"], "description": pl.get("description", ""), "nx": nx, "ny": ny, "dx_km": pl["dx_km"], "dy_km": pl["dy_km"],
            "strike_deg": pl["strike_deg"], "dip_deg": pl["dip_deg"], "rake_deg": pl.get("rake_deg", 90.0),
            "hypocenter": {"cell_ix_1based": hix, "cell_iy_1based": hiy, "lat": anchor_lat, "lon": anchor_lon, "depth_km": cz / 1e3,
                           "anchor_source": hyp, "note": "cell centre nearest the anchor hypocentre after the top-edge slide"},
            "top_edge_depth_km": pl.get("top_edge_depth_km")}
    return rows, meta


# ----------------------------------------------------------------------------
# USGS basic_inversion.param parser
# ----------------------------------------------------------------------------
def parse_usgs_param(path):
    lines = Path(path).read_text().splitlines()
    m = re.search(r"nx\(Along-strike\)=\s*(\d+)\s+Dx\s*=\s*([\d.]+)\s*km\s+ny\(downdip\)=\s*(\d+)\s+Dy\s*=\s*([\d.]+)\s*km", lines[1])
    if not m:
        raise SystemExit("cannot parse fault segment header (line 2)")
    nx, dx_km, ny, dy_km = int(m[1]), float(m[2]), int(m[3]), float(m[4])
    m = re.search(r"EQ in cell\s*\(\s*(\d+)\s*,\s*(\d+)\s*\).*Lon:\s*([\d.]+)\s+Lat:\s*([\d.]+)", lines[2])
    if not m:
        raise SystemExit("cannot parse hypocenter line (line 3)")
    hypo = {"cell_ix_1based": int(m[1]), "cell_iy_1based": int(m[2]), "lon": float(m[3]), "lat": float(m[4])}
    ci = next(i for i, l in enumerate(lines) if l.strip().startswith("#Lon.") and "Depth" in l)
    corners = []
    for l in lines[ci + 1: ci + 6]:
        lon, lat, dep = (float(v) for v in l.split()[:3])
        corners.append({"lon": lon, "lat": lat, "depth_km": dep})
    ti = next(i for i, l in enumerate(lines) if l.strip().startswith("#Lat.") and "slip" in l)
    rows = []
    for l in lines[ti + 1:]:
        if not l.strip() or l.strip().startswith("#"):
            continue
        v = [float(t) for t in l.split()]
        if len(v) != 11:
            raise SystemExit(f"unexpected subfault row: {l!r}")
        rows.append(v)
    if len(rows) != nx * ny:
        raise SystemExit(f"expected {nx*ny} subfault rows, found {len(rows)}")
    subs = []
    for k, v in enumerate(rows):
        lat, lon, dep_km, slip_cm, rake, strike, dip, t_rup, t_ris, t_fal, mo_dyncm = v
        iy, ix = divmod(k, nx)  # file order: along strike fastest, then down dip
        subs.append({
            "index": k + 1, "ix": ix + 1, "iy": iy + 1,
            "lat": lat, "lon": lon, "depth_km": dep_km,
            "slip_m": slip_cm / 100.0, "rake_deg": rake, "strike_deg": strike, "dip_deg": dip,
            "t_rup_s": t_rup, "t_rise_s": t_ris, "t_fall_s": t_fal, "moment_Nm": mo_dyncm * 1e-7,
        })
    return {"nx": nx, "ny": ny, "dx_km": dx_km, "dy_km": dy_km, "hypocenter": hypo,
            "corners": corners, "subfaults": subs}


# ----------------------------------------------------------------------------
# parameters.in helpers
# ----------------------------------------------------------------------------
def get_key(text, key):
    found = re.findall(r"^[ \t]*" + re.escape(key) + r"[ \t]*=[ \t]*(\S+)", text, re.M)
    if len(found) != 1:
        raise SystemExit(f"key {key!r} found {len(found)} times in template")
    return found[0]


def set_key(text, key, value):
    pat = re.compile(r"^([ \t]*" + re.escape(key) + r"[ \t]*=[ \t]*)(.*)$", re.M)
    if len(pat.findall(text)) != 1:
        raise SystemExit(f"key {key!r} found {len(pat.findall(text))} times in template (need exactly 1)")
    return pat.sub(lambda m: m.group(1) + str(value), text)


def ensure_key(text, key, value, after_key):
    """Set key if present, else insert 'key = value' right after after_key's line."""
    if re.search(r"^[ \t]*" + re.escape(key) + r"[ \t]*=", text, re.M):
        return set_key(text, key, value)
    pat = re.compile(r"^([ \t]*" + re.escape(after_key) + r"[ \t]*=.*)$", re.M)
    if len(pat.findall(text)) != 1:
        raise SystemExit(f"anchor key {after_key!r} not unique in template")
    return pat.sub(lambda m: m.group(1) + f"\n{key} = {value}", text)


def set_station_block(text, rows):
    pat = re.compile(r"^output_stations[ \t]*=[ \t]*$", re.M)
    if len(pat.findall(text)) != 1:
        raise SystemExit("template must contain exactly one empty 'output_stations =' line")
    block = "output_stations =\n" + "\n".join(f"{lat:.6f}  {lon:.6f}  {dep:.3f}" for lat, lon, dep in rows)
    return pat.sub(block, text)


def read_stations(path):
    st = []
    for raw in Path(path).read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 3:
            raise SystemExit(f"bad station line: {raw!r}")
        name, lat, lon = parts[0], float(parts[1]), float(parts[2])
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise SystemExit(f"station name {name!r} must be alphanumeric (used as directory name)")
        st.append({"name": name, "lat": lat, "lon": lon})
    if not st:
        raise SystemExit("station list is empty")
    if len({s["name"] for s in st}) != len(st):
        raise SystemExit("duplicate station names")
    return st


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def ramp_table(solver_dt, rise_s):
    """Held linear 0 -> 1 ramp over rise_s, tabulated at the solver step."""
    n = int(round(rise_s / solver_dt))
    if abs(n * solver_dt - rise_s) > 1e-9 or n < 1:
        raise SystemExit("ramp rise must be an integer number of solver steps")
    samples = [k / n for k in range(n + 1)]
    text = f"{n+1}\n0.0\n{solver_dt:.6g}\n" + "\n".join(f"{s:.6f}" for s in samples) + "\n"
    return text, samples


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--param", default=None, help="USGS basic_inversion.param (optional; adds plane 'usgs')")
    ap.add_argument("--template-dir", default=str(HERE / "template"))
    ap.add_argument("--stations", default=str(HERE / "stations.txt"))
    ap.add_argument("--out", default=str(HERE / "build"))
    ap.add_argument("--force-n", type=float, default=1.0e12, help="body-force amplitude F0 [N]")
    ap.add_argument("--directions", default="X,Y,Z", help="solver force directions per station")
    ap.add_argument("--validation-patch", default="none",
                    help="SRFH validation patch: '<plane>:<ix>,<iy>', USGS subfault index (1-based), 'max-slip' (USGS), or 'none'")
    ap.add_argument("--remote-root", default="/scratch/<group>/<user>/hercules/Fault-Inversion/Ridgecrest2019/recip_runs")
    ap.add_argument("--clean", action="store_true", help="remove an existing --out tree first")
    ap.add_argument("--planes", default=None, help="JSON with extra receiver planes (planes_v2.json); the USGS plane is always plane 'usgs'")
    args = ap.parse_args()

    tdir = Path(args.template_dir)
    out = Path(args.out)
    if out.exists():
        if not args.clean:
            raise SystemExit(f"{out} exists; pass --clean to regenerate")
        shutil.rmtree(out)
    (out / "cases").mkdir(parents=True)

    if args.param:
        model = parse_usgs_param(args.param)
        subs = model["subfaults"]
        area_m2 = model["dx_km"] * 1e3 * model["dy_km"] * 1e3
        for sf in subs:
            sf["plane"], sf["area_m2"] = "usgs", area_m2
        planes_meta = {"usgs": {"name": "usgs", "description": "USGS finite-fault plane (basic_inversion.param)",
                                "nx": model["nx"], "ny": model["ny"], "dx_km": model["dx_km"], "dy_km": model["dy_km"],
                                "strike_deg": subs[0]["strike_deg"], "dip_deg": subs[0]["dip_deg"], "rake_deg": None,
                                "hypocenter": model["hypocenter"], "top_edge_depth_km": None}}
    else:
        model, subs, area_m2, planes_meta = None, [], None, {}
        if not args.planes:
            raise SystemExit("give --param and/or --planes")
    planes_json = None
    stations = read_stations(args.stations)
    dirs = [d.strip().upper() for d in args.directions.split(",") if d.strip()]
    if any(d not in ("X", "Y", "Z") for d in dirs):
        raise SystemExit("--directions must be a subset of X,Y,Z")

    ptxt = (tdir / "parameters.in").read_text()
    stxt = (tdir / "source.in").read_text()

    # --- domain / time settings from the template ---------------------------
    dom = Domain(
        lat0=float(get_key(ptxt, "region_origin_latitude_deg")),
        lon0=float(get_key(ptxt, "region_origin_longitude_deg")),
        len_north=float(get_key(ptxt, "region_length_north_m")),
        len_east=float(get_key(ptxt, "region_length_east_m")),
        depth_deep=float(get_key(ptxt, "region_depth_deep_m")),
        topo_base=float(get_key(ptxt, "topographybase_zcoord")),
        azimuth=float(get_key(ptxt, "region_azimuth_leftface_deg")),
    )
    if get_key(ptxt, "include_topography").lower() != "yes":
        raise SystemExit("template must have include_topography = yes (depth convention below assumes it)")
    end_t = float(get_key(ptxt, "simulation_end_time_sec"))
    dt = float(get_key(ptxt, "simulation_delta_time_sec"))
    rate = int(get_key(ptxt, "output_stations_print_rate"))
    out_dt = dt * rate
    n_samples = int(round(end_t / out_dt)) + 1
    topo = Topo(tdir / "topography" / "topography.in", dom.len_north, dom.len_east)
    mat = Material(tdir / "materialfiles", get_key(ptxt, "type_of_etree"))
    stf_text, stf_samples = ramp_table(dt, out_dt)
    subs_all = list(subs)
    if args.planes:
        planes_json = json.loads(Path(args.planes).read_text())
        for pl in planes_json["planes"]:
            if pl["name"] in planes_meta:
                raise SystemExit(f"duplicate plane name {pl['name']}")
            rows, meta = plane_patches(dom, planes_json[pl.get("anchor", "hypocentre")], pl)
            for r in rows:
                r["plane"], r["area_m2"] = pl["name"], pl["dx_km"] * 1e3 * pl["dy_km"] * 1e3
            subs_all.extend(rows)
            planes_meta[pl["name"]] = meta

    # --- common parameters.in edits ------------------------------------------
    common = ptxt
    common = set_key(common, "mesh_etree_output_file", "../../shared/mesh.e")
    common = set_key(common, "3D_velocity_model_directory", "../../shared/materialfiles")
    common = set_key(common, "topography_directory", "../../shared/topography")
    common = set_key(common, "source_directory", "inputfiles/sourcefiles")
    common = set_key(common, "source_directory_output", "outputfiles/srctmp")
    common = set_key(common, "output_stations_directory", "outputfiles/stations")
    common = set_key(common, "mesh_only_mode", "0")

    # --- receivers = USGS patches inside the domain and in solid material --
    sub_rows, receivers = [], []
    for sf in subs_all:
        x, y = dom.xy(sf["lat"], sf["lon"])
        d_sea = sf["depth_km"] * 1e3
        z_solver = d_sea + dom.topo_base
        h = topo.height(x, y)
        depth_input = d_sea + h
        inside = dom.inside(x, y, z_solver)
        vs_min, water = (math.nan, math.nan)
        if inside:
            vs_min, water = mat.probe(x, y, depth_input, z_solver)
        in_water = inside and (vs_min <= 0.0 or depth_input < water)
        usable = inside and not in_water
        row = {**sf, "depth_m_sea_level": d_sea, "z_solver_m": z_solver,
               "topo_height_m": round(h, 3), "depth_input_m": round(depth_input, 3),
               "x_north_m": round(x, 3), "y_east_m": round(y, 3),
               "inside_domain": inside, "in_water": in_water, "usable": usable,
               "min_lateral_margin_m": round(dom.lateral_margin(x, y), 1),
               "to_bottom_m": round(dom.depth_deep - z_solver, 1),
               "corner_min_vs_mps": vs_min, "corner_max_water_m": water,
               "strike_eff_deg": round(sf["strike_deg"] + dom.convergence_deg(sf["lat"], sf["lon"]), 4),
               "receiver_index": None}
        sub_rows.append(row)
    for n, row in enumerate(r for r in sub_rows if r["usable"]):
        row["receiver_index"] = n
        receivers.append({"receiver_index": n, "station_file": f"station.{n}", "plane": row["plane"], "subfault": row["index"],
                          "ix": row["ix"], "iy": row["iy"], "lat": row["lat"], "lon": row["lon"],
                          "depth_m_sea_level": row["depth_m_sea_level"], "depth_input_m": row["depth_input_m"],
                          "expected_z_solver_m": row["z_solver_m"], "topo_height_m": row["topo_height_m"],
                          "x_north_m": row["x_north_m"], "y_east_m": row["y_east_m"],
                          "area_m2": row["area_m2"], "strike_deg": row["strike_deg"], "strike_eff_deg": row["strike_eff_deg"],
                          "dip_deg": row["dip_deg"], "usgs_rake_deg": row["rake_deg"], "usgs_slip_m": row["slip_m"],
                          "usgs_t_rup_s": row["t_rup_s"], "usgs_t_rise_s": row["t_rise_s"], "usgs_t_fall_s": row["t_fall_s"]})
    if not receivers:
        raise SystemExit("no usable receivers")
    rec_block = [(r["lat"], r["lon"], r["depth_input_m"]) for r in receivers]

    # --- station (force source) geometry ------------------------------------
    st_rows = []
    for i, s in enumerate(stations):
        x, y = dom.xy(s["lat"], s["lon"])
        if not dom.inside(x, y, 0.0):
            raise SystemExit(f"station {s['name']} is outside the domain ({x:.0f}, {y:.0f})")
        st_rows.append({"station_index": i, **s, "x_north_m": round(x, 3), "y_east_m": round(y, 3),
                        "topo_height_m": round(topo.height(x, y), 3),
                        "convergence_deg": round(dom.convergence_deg(s["lat"], s["lon"]), 5),
                        "min_lateral_margin_m": round(dom.lateral_margin(x, y), 1)})

    # --- FORCE cases -----------------------------------------------------------
    force_params = common
    force_params = set_key(force_params, "number_output_stations", str(len(receivers)))
    force_params = set_key(force_params, "print_station_velocities", "no")
    force_params = set_key(force_params, "print_station_accelerations", "no")
    force_params = ensure_key(force_params, "print_station_strains", "yes", "print_station_accelerations")
    force_params = ensure_key(force_params, "print_station_stresses", "no", "print_station_strains")
    force_params = set_station_block(force_params, rec_block)
    force_import = set_key(set_key(force_params, "output_mesh", "0"), "mesh_input_mode", "1")
    force_meshgen = set_key(set_key(force_params, "output_mesh", "1"), "mesh_input_mode", "0")

    # keep the template's generic source keys, swap the type and add the force block
    src_common = set_key(stxt, "type_of_source", "force")
    src_common = re.sub(r"^[ \t]*number_of_point_sources[ \t]*=.*\n?", "", src_common, flags=re.M)
    src_common = re.sub(r"^[ \t]*srfh_depth_reference[ \t]*=.*\n?", "", src_common, flags=re.M)
    if get_key(src_common, "source_function_type").lower() != "discrete":
        raise SystemExit("template source.in must use source_function_type = discrete")

    case_rows, case_list = [], []
    for s in st_rows:
        for d in dirs:
            fx, fy, fz = [(args.force_n if d == ax else 0.0) for ax in ("X", "Y", "Z")]
            name = f"{s['name']}_{d}"
            cdir = out / "cases" / name
            sdir = cdir / "inputfiles" / "sourcefiles"
            sdir.mkdir(parents=True)
            (cdir / "inputfiles" / "parameters.in").write_text(force_import)
            (cdir / "inputfiles" / "parameters_meshgen.in").write_text(force_meshgen)
            src = (src_common.rstrip("\n") + "\n"
                   f"# Reciprocal body force at station {s['name']}: F0 = {args.force_n:.6e} N along solver {d}\n"
                   f"# (X = grid north, Y = grid east, Z = down), ramp 0->1 over {out_dt:g} s, held.\n"
                   "lonlat_or_cartesian       =  0\n"
                   f"hypocenter_lat_deg        =  {s['lat']:.6f}\n"
                   f"hypocenter_long_deg       =  {s['lon']:.6f}\n"
                   "hypocenter_depth_m        =  0.0\n"
                   f"force_x_n                 =  {fx:.6e}\n"
                   f"force_y_n                 =  {fy:.6e}\n"
                   f"force_z_n                 =  {fz:.6e}\n")
            (sdir / "source.in").write_text(src)
            (sdir / "forcefunction.in").write_text(stf_text)
            case_rows.append({"case": name, "kind": "force", "station": s["name"], "station_index": s["station_index"],
                              "direction": d, "lat": s["lat"], "lon": s["lon"], "depth_input_m": 0.0,
                              "force_x_n": fx, "force_y_n": fy, "force_z_n": fz, "n_output_stations": len(receivers)})
            case_list.append(name)

    # --- SRFH validation case -------------------------------------------------
    validation = None
    if args.validation_patch.lower() != "none":
        if ":" in args.validation_patch:
            pname, cell = args.validation_patch.split(":")
            vix, viy = (int(v) for v in cell.split(","))
            vrow = next((r for r in sub_rows if r["usable"] and r["plane"] == pname and r["ix"] == vix and r["iy"] == viy), None)
            if vrow is None:
                raise SystemExit(f"validation patch {args.validation_patch} is not a usable receiver")
        else:
            usable = [r for r in sub_rows if r["usable"] and r["plane"] == "usgs"]
            if not usable:
                raise SystemExit("no USGS plane: name the validation patch as <plane>:<ix>,<iy>")
            if args.validation_patch.lower() == "max-slip":
                vrow = max(usable, key=lambda r: r["slip_m"])
            else:
                idx = int(args.validation_patch)
                vrow = next((r for r in usable if r["index"] == idx), None)
                if vrow is None:
                    raise SystemExit(f"validation patch {idx} is not a usable receiver")
        name = f"validation_srfh_{vrow['plane']}_sf{vrow['index']:03d}"
        vparams = common
        vparams = set_key(vparams, "number_output_stations", str(len(st_rows)))
        vparams = set_key(vparams, "print_station_velocities", "yes")
        vparams = set_key(vparams, "print_station_accelerations", "no")
        vparams = ensure_key(vparams, "print_station_strains", "no", "print_station_accelerations")
        vparams = ensure_key(vparams, "print_station_stresses", "no", "print_station_strains")
        vparams = set_station_block(vparams, [(s["lat"], s["lon"], 0.0) for s in st_rows])
        cdir = out / "cases" / name
        sdir = cdir / "inputfiles" / "sourcefiles"
        sdir.mkdir(parents=True)
        (cdir / "inputfiles" / "parameters.in").write_text(set_key(set_key(vparams, "output_mesh", "0"), "mesh_input_mode", "1"))
        (cdir / "inputfiles" / "parameters_meshgen.in").write_text(set_key(set_key(vparams, "output_mesh", "1"), "mesh_input_mode", "0"))
        vsrc = set_key(stxt, "type_of_source", "srfh")
        vsrc = re.sub(r"^([ \t]*number_of_point_sources[ \t]*=[ \t]*).*$", r"\g<1>1", vsrc, flags=re.M)
        vsrc = re.sub(r"^[ \t]*srfh_depth_reference[ \t]*=.*\n?", "", vsrc, flags=re.M)
        vsrc = vsrc.rstrip("\n") + (f"\n# Validation: 1 m slip on patch {vrow['index']} of plane {vrow['plane']}; coords.in depth = catalogue depth below sea level,\n"
                                    "# same ramp STF as the reciprocal force runs; compare with assemble_gf.py --validate.\n"
                                    "srfh_depth_reference      =  sea_level\n")
        (sdir / "source.in").write_text(vsrc)
        (sdir / "coords.in").write_text(f"{vrow['lon']:.6f} {vrow['lat']:.6f} {vrow['depth_m_sea_level']:.3f}\n")
        (sdir / "area.in").write_text(f"{vrow['area_m2']:.1f}\n")
        (sdir / "strike.in").write_text(f"{vrow['strike_deg']:.4f}\n")
        (sdir / "dip.in").write_text(f"{vrow['dip_deg']:.4f}\n")
        (sdir / "rake.in").write_text(f"{vrow['rake_deg']:.4f}\n")
        (sdir / "slip.in").write_text("1.0000\n")
        (sdir / "slipfunction.in").write_text(stf_text)
        validation = {"case": name, "subfault": vrow["index"], "receiver_index": vrow["receiver_index"],
                      "lat": vrow["lat"], "lon": vrow["lon"], "depth_m_sea_level": vrow["depth_m_sea_level"],
                      "depth_input_m": vrow["depth_m_sea_level"], "srfh_depth_reference": "sea_level",
                      "expected_z_solver_m": vrow["z_solver_m"],
                      "slip_m": 1.0, "area_m2": vrow["area_m2"], "plane": vrow["plane"], "strike_deg": vrow["strike_deg"],
                      "strike_eff_deg_predicted": vrow["strike_eff_deg"], "dip_deg": vrow["dip_deg"],
                      "rake_deg": vrow["rake_deg"], "usgs_slip_m": vrow["slip_m"]}
        case_rows.append({"case": name, "kind": "srfh_validation", "station": "", "station_index": "",
                          "direction": "", "lat": vrow["lat"], "lon": vrow["lon"], "depth_input_m": vrow["depth_m_sea_level"],
                          "force_x_n": "", "force_y_n": "", "force_z_n": "", "n_output_stations": len(st_rows)})
        case_list.append(name)

    # --- lists, tables, metadata ------------------------------------------------
    (out / "case-list.txt").write_text("\n".join(case_list) + "\n")
    write_csv(out / "receivers.csv", receivers)
    write_csv(out / "subfaults.csv", sub_rows)
    write_csv(out / "stations.csv", st_rows)
    write_csv(out / "cases.csv", case_rows)

    n_out = sum(1 for r in sub_rows if not r["inside_domain"])
    n_wet = sum(1 for r in sub_rows if r["in_water"])
    tot_mo = sum(s["moment_Nm"] for s in subs) if subs else 0.0
    summary = {
        "generated_by": "make_reciprocity_cases.py",
        "usgs_model": {k: model[k] for k in ("nx", "ny", "dx_km", "dy_km", "hypocenter", "corners")} if model else None,
        "n_subfaults": len(subs), "n_receivers": len(receivers),
        "n_subfaults_outside_domain": n_out, "n_subfaults_in_water": n_wet,
        "receiver_moment_fraction": (sum(r["moment_Nm"] for r in sub_rows if r["usable"] and r["plane"] == "usgs") / tot_mo) if tot_mo > 0 else None,
        "planes": {k: dict(v, n_patches=sum(1 for r in sub_rows if r["plane"] == k), n_receivers=sum(1 for r in sub_rows if r["plane"] == k and r["usable"]))
                   for k, v in planes_meta.items()},
        "planes_file": args.planes, "planes_input": planes_json,
        "subfault_area_m2": area_m2, "total_usgs_moment_Nm": tot_mo,
        "stations": [s["name"] for s in st_rows], "force_directions": dirs,
        "n_cases": len(case_list), "validation": validation,
        "domain": {"origin_lat": dom.lat0, "origin_lon": dom.lon0, "utm_zone": dom.zone, "azimuth_deg": dom.azimuth,
                   "frame": "x = c*N + s*E, y = -s*N + c*E (horizontal_frame.h), azimuth clockwise from grid north",
                   "length_north_m": dom.len_north, "length_east_m": dom.len_east,
                   "depth_deep_m": dom.depth_deep, "topographybase_zcoord_m": dom.topo_base,
                   "type_of_etree": mat.etree},
        "time": {"end_s": end_t, "solver_dt_s": dt, "station_print_rate": rate,
                 "station_dt_s": out_dt, "station_samples_expected": n_samples},
        "kernel_convention": {
            "force_amplitude_n": args.force_n,
            "force_axes": {"X": f"solver x = azimuth {dom.azimuth} deg from grid north", "Y": f"solver y = azimuth {dom.azimuth + 90} deg", "Z": "down"},
            "stf": {"type": "held linear ramp 0->1", "rise_s": out_dt, "tinit_s": 0.0,
                    "table_dt_s": dt, "samples": stf_samples,
                    "note": "ramp spans exactly one station-output interval; kernel = ramp-step response"},
            "strain_columns": ["Eps_XX", "Eps_YY", "Eps_ZZ", "Eps_XY", "Eps_YZ", "Eps_XZ"],
            "strain_type": "tensor strain (eps_ij = (du_i/dx_j + du_j/dx_i)/2)",
            "receiver_depth": "depth_input = depth_below_sea_level + topography height; solver Z = topographybase_zcoord + depth_below_sea_level",
            "validation_source_depth": "srfh_depth_reference = sea_level; coords.in depth = USGS depth below sea level; solver Z = topographybase_zcoord + depth",
            "effective_strike": "geographic strike + convergence_deg (atan2 of a +0.1 deg latitude step in the solver frame), as Hercules applies",
            "reconstruction": "u_k(station,t) = (mu*A/F0) * sum_ij v_ij(strike_eff,dip,rake) * eps_ij^(k)(patch,t) for 1 m slip with the same ramp; "
                              "general slip: sum over 0.015 s slip increments of shifted kernels (assemble_gf.py)",
        },
        "remote_root": args.remote_root,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    rep = []
    if model:
        rep.append(f"USGS model: {model['nx']} x {model['ny']} subfaults, {model['dx_km']} x {model['dy_km']} km, area {area_m2:.3e} m^2, "
                   f"M0 {tot_mo:.3e} N m (Mw {(2/3)*(math.log10(tot_mo)-9.1):.2f})")
    rep.append(f"Domain: origin ({dom.lat0},{dom.lon0}) UTM {dom.zone}, azimuth {dom.azimuth} deg; X (north length) {dom.len_north:.0f} m, Y (east length) {dom.len_east:.0f} m, "
               f"depth {dom.depth_deep:.0f} m, topo base {dom.topo_base:.0f} m, etree {mat.etree}")
    rep.append(f"Time: {end_t:.0f} s, solver dt {dt} s, station dt {out_dt:.4f} s, {n_samples} samples; "
               f"force ramp {out_dt:g} s ({len(stf_samples)} table samples)")
    rep.append(f"Cases: {len(st_rows)} stations x {len(dirs)} directions = {len(st_rows)*len(dirs)} FORCE runs"
               + (f" + 1 SRFH validation run ({validation['case']})" if validation else ""))
    rep.append(f"Receivers (strain stations per FORCE run): {len(receivers)} of {len(sub_rows)} patches"
               + (f" ({100*summary['receiver_moment_fraction']:.1f}% of the USGS moment)" if model else ""))
    rep.append("")
    rep.append("Stations (force sources), solver frame:")
    for s in st_rows:
        rep.append(f"  {s['station_index']:2d} {s['name']:>6s} lat {s['lat']:.4f} lon {s['lon']:.4f}  x_north {s['x_north_m']:9.0f}  "
                   f"y_east {s['y_east_m']:9.0f}  topo {s['topo_height_m']:7.1f} m  convergence {s['convergence_deg']:+.3f} deg  "
                   f"margin {s['min_lateral_margin_m']:.0f} m")
    rep.append("")
    rep.append(f"Patches outside the domain box: {n_out}")
    for r in sub_rows:
        if not r["inside_domain"]:
            rep.append(f"  sf{r['index']:03d} (ix={r['ix']},iy={r['iy']}) depth {r['depth_km']:.1f} km  x_north {r['x_north_m']:9.0f}  "
                       f"y_east {r['y_east_m']:9.0f}  slip {r['slip_m']:.3f} m")
    rep.append(f"Patches inside the box but in water (Vs = 0 in the 3-D model at the patch): {n_wet}")
    for r in sub_rows:
        if r["in_water"]:
            rep.append(f"  sf{r['index']:03d} depth {r['depth_km']:.1f} km  topo {r['topo_height_m']:.0f} m  water {r['corner_max_water_m']:.0f} m  slip {r['slip_m']:.3f} m")
    rep.append("Receivers within 5 km of a lateral boundary (inside CPML or close to it):")
    for r in sub_rows:
        if r["usable"] and r["min_lateral_margin_m"] < 5000:
            rep.append(f"  sf{r['index']:03d} station.{r['receiver_index']} margin {r['min_lateral_margin_m']:.0f} m  slip {r['slip_m']:.3f} m")
    rep.append("")
    rep.append("Receiver depth check (surface-relative input vs sea-level depth): topography height range at patches "
               f"{min(r['topo_height_m'] for r in sub_rows):.0f}..{max(r['topo_height_m'] for r in sub_rows):.0f} m; "
               f"minimum corner Vs at receivers {min(r['corner_min_vs_mps'] for r in sub_rows if r['usable']):.0f} m/s")
    rep.append("Per down-dip row: depth, slip range, moment fraction, receivers")
    for iy in range(1, (model["ny"] if model else 0) + 1):
        rr = [r for r in sub_rows if r["iy"] == iy and r["plane"] == "usgs"]
        mo = sum(r["moment_Nm"] for r in rr)
        rep.append(f"  row {iy:2d}: depth {rr[0]['depth_km']:5.1f} km  slip {min(r['slip_m'] for r in rr):.3f}-{max(r['slip_m'] for r in rr):.3f} m  "
                   f"moment {100*mo/tot_mo:5.1f}%  receivers {sum(1 for r in rr if r['usable'])}/{len(rr)}")
    for k, meta in planes_meta.items():
        if k == "usgs":
            continue
        rr = [r for r in sub_rows if r["plane"] == k]
        rep.append("")
        rep.append(f"Extra plane '{k}': {meta['description']}")
        rep.append(f"  strike {meta['strike_deg']} dip {meta['dip_deg']} {meta['nx']}x{meta['ny']} of {meta['dx_km']}x{meta['dy_km']} km; hypocentre cell "
                   f"(ix {meta['hypocenter']['cell_ix_1based']}, iy {meta['hypocenter']['cell_iy_1based']}) at {meta['hypocenter']['lat']:.4f} N {meta['hypocenter']['lon']:.4f} E "
                   f"{meta['hypocenter']['depth_km']:.2f} km; receivers {sum(1 for r in rr if r['usable'])}/{len(rr)}; "
                   f"min lateral margin {min(r['min_lateral_margin_m'] for r in rr):.0f} m; x_north {min(r['x_north_m'] for r in rr):.0f}-{max(r['x_north_m'] for r in rr):.0f} m, "
                   f"y_east {min(r['y_east_m'] for r in rr):.0f}-{max(r['y_east_m'] for r in rr):.0f} m")
        for iy in range(1, meta["ny"] + 1):
            r2 = [r for r in rr if r["iy"] == iy]
            rep.append(f"  row {iy:2d}: depth {r2[0]['depth_km']:5.1f} km  receivers {sum(1 for r in r2 if r['usable'])}/{len(r2)}"
                       + (f"  in water: {' '.join('ix%d' % r['ix'] for r in r2 if r['in_water'])}" if any(r['in_water'] for r in r2) else "")
                       + (f"  outside: {' '.join('ix%d' % r['ix'] for r in r2 if not r['inside_domain'])}" if any(not r['inside_domain'] for r in r2) else ""))
    if validation:
        rep.append("")
        rep.append(f"Validation SRFH patch {validation['plane']} sf{validation['subfault']:03d} = station.{validation['receiver_index']}: depth {validation['depth_m_sea_level']/1e3:.2f} km "
                   f"(input {validation['depth_input_m']:.1f} m), strike {validation['strike_deg']} -> effective {validation['strike_eff_deg_predicted']:.3f}, "
                   f"dip {validation['dip_deg']}, rake {validation['rake_deg']}, plane slip {validation['usgs_slip_m']:.2f} m")
    (out / "geometry_report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))
    print(f"\nWrote {len(case_list)} cases under {out/'cases'}")


if __name__ == "__main__":
    main()
