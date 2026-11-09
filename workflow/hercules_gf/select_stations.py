#!/usr/bin/env python3
"""
Select the strong-motion stations that lie inside the Hercules domain and
write them to stations.txt for make_reciprocity_cases.py.

Inputs
  --resp      GDMS response table (Station Channel Location Latitude Longitude
              Elevation Depth Azimuth Start_time End_time Constant), one row per
              channel;
  --archive   the waveform archive (tgz) whose member names
              TW.<STA>.<LOC>.<CHA>.D.<yyyy>.<ddd>.<hhmmss>.xy say which stations
              actually have records (or --archive-list: a text listing of it);
  --template-dir  the Hercules template (parameters.in gives the domain box,
              topography/topography.in the model surface).

A station is SELECTED when
  * it has HLE, HLN and HLZ records in the archive,
  * its (lat, lon) maps inside the domain box, and
  * its distance to the nearest lateral domain face is >= --min-margin-m
    (default 6000 m: the solver derives the CPML thickness from the LARGEST
    boundary element, cpml_layers = 10 x 468.75 m = 4687.5 m for this mesh, and
    a point force inside or against the absorbing layer gives no usable Green's
    function; 6 km leaves ~1.3 km of elastic medium between source and CPML).
Stations with a margin below --flag-margin-m (default 5000 m) are kept but
flagged so they can be pruned later.  Each station is also probed against the
3-D material model: in_model_water = the nearest 500 m model column has
Vs = 0 at the surface (a body force there would act in an acoustic element);
such stations are kept unless --exclude-wet is given, and are always reported.
Every station is written to --out-csv with the solver-frame coordinates and
the decision.
"""
import argparse
import csv
import re
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_reciprocity_cases import Domain, Topo, Material, get_key  # noqa: E402

MEMBER = re.compile(r"(?:^|/)TW\.([A-Z0-9]+)\.(\d*)\.(HL[ENZ])\.D\.(\d{4})\.(\d{3})\.(\d{6})\.xy$")


def read_resp(path):
    """station -> dict(lat, lon, elev_m, channels{cha: (start, end)})."""
    st = {}
    with open(path) as f:
        header = f.readline().split()
        want = ["Station", "Channel", "Location", "Latitude", "Longitude", "Elevation", "Start_time", "End_time"]
        if header[: len(want)] != want[:3] + want[3:6] and header[:6] != want[:6]:
            raise SystemExit(f"unexpected header in {path}: {header}")
        for raw in f:
            p = raw.split()
            if len(p) < 10 or not re.fullmatch(r"[A-Z0-9]+", p[0]):
                continue  # footer / blank
            name, cha, lat, lon, elev = p[0], p[1], float(p[3]), float(p[4]), float(p[5])
            rec = st.setdefault(name, {"lat": lat, "lon": lon, "elev_m": elev, "channels": {}})
            if abs(rec["lat"] - lat) > 1e-6 or abs(rec["lon"] - lon) > 1e-6:
                raise SystemExit(f"{name}: inconsistent coordinates between channels")
            rec["channels"][cha] = (p[8], p[9])
    return st


def archive_members(archive=None, listing=None):
    names = []
    if listing:
        names = Path(listing).read_text().split()
    else:
        with tarfile.open(archive, "r:*") as tf:
            names = tf.getnames()
    have = {}
    for n in names:
        m = MEMBER.search(n)
        if m:
            sta, _loc, cha, _y, _d, hms = m.groups()
            have.setdefault(sta, {}).setdefault(cha, []).append(hms)
    return have


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = HERE.parent / "Station_data" / "Hualien2024"
    ap.add_argument("--resp", default=str(data / "GDMSResp.txt"))
    ap.add_argument("--archive", default=str(data / "Hualien0403.tgz"))
    ap.add_argument("--archive-list", default=None, help="text listing of the archive instead of reading it")
    ap.add_argument("--template-dir", default=str(HERE / "template"))
    ap.add_argument("--min-margin-m", type=float, default=6000.0)
    ap.add_argument("--flag-margin-m", type=float, default=5000.0)
    ap.add_argument("--exclude-wet", action="store_true",
                    help="drop stations whose nearest material column is water at the surface")
    ap.add_argument("--event-date", default="2024-04-02")
    ap.add_argument("--out-stations", default=str(HERE / "stations.txt"))
    ap.add_argument("--out-csv", default=str(HERE / "stations_all.csv"))
    args = ap.parse_args()

    tdir = Path(args.template_dir)
    ptxt = (tdir / "parameters.in").read_text()
    dom = Domain(lat0=float(get_key(ptxt, "region_origin_latitude_deg")),
                 lon0=float(get_key(ptxt, "region_origin_longitude_deg")),
                 len_north=float(get_key(ptxt, "region_length_north_m")),
                 len_east=float(get_key(ptxt, "region_length_east_m")),
                 depth_deep=float(get_key(ptxt, "region_depth_deep_m")),
                 topo_base=float(get_key(ptxt, "topographybase_zcoord")),
                 azimuth=float(get_key(ptxt, "region_azimuth_leftface_deg")))
    topo = Topo(tdir / "topography" / "topography.in", dom.len_north, dom.len_east)
    mat = Material(tdir / "materialfiles", get_key(ptxt, "type_of_etree"))

    def water_probe(x, y):
        """(nearest column is water, any of the 4 surrounding columns is water, nearest-column surface Vs)."""
        ix = max(0, min(int(round((x - mat.xs[0]) / mat.dx)), len(mat.xs) - 1))
        iy = max(0, min(int(round((y - mat.ys[0]) / mat.dy)), len(mat.ys) - 1))
        r0, _ = mat.column(ix, iy)
        vs_near = mat.vs[r0]
        any_wet = any(mat.vs[mat.column(cx, cy)[0]] == 0.0 for cx, cy in mat.corner_columns(x, y))
        return vs_near == 0.0, any_wet, vs_near

    resp = read_resp(args.resp)
    have = archive_members(args.archive, args.archive_list)
    missing_meta = sorted(set(have) - set(resp))
    if missing_meta:
        raise SystemExit(f"stations with records but no metadata: {missing_meta}")

    rows = []
    for name in sorted(have):
        r = resp[name]
        x, y = dom.xy(r["lat"], r["lon"])
        inside = dom.inside(x, y, 0.0)
        margin = dom.lateral_margin(x, y) if inside else -1.0
        chans = sorted(have[name])
        complete = chans == ["HLE", "HLN", "HLZ"]
        segments = max(len(v) for v in have[name].values())
        active = all(s <= args.event_date <= e for s, e in r["channels"].values())
        wet, wet_near, vs_near = water_probe(x, y) if inside else (False, False, "")
        selected = inside and complete and margin >= args.min_margin_m and not (args.exclude_wet and wet)
        reason = ("outside domain" if not inside else
                  f"margin {margin:.0f} m < {args.min_margin_m:.0f} m" if margin < args.min_margin_m else
                  "incomplete components" if not complete else
                  "nearest material column is water" if (args.exclude_wet and wet) else "")
        rows.append({
            "name": name, "lat": r["lat"], "lon": r["lon"], "elev_m": r["elev_m"],
            "x_north_m": round(x, 3), "y_east_m": round(y, 3),
            "topo_height_m": round(topo.height(x, y), 3) if inside else "",
            "convergence_deg": round(dom.convergence_deg(r["lat"], r["lon"]), 5),
            "inside_domain": inside, "min_lateral_margin_m": round(margin, 1) if inside else "",
            "near_boundary": bool(inside and margin < args.flag_margin_m),
            "in_model_water": wet, "model_water_within_500m": wet_near, "model_surface_vs_mps": vs_near,
            "components": "".join(c[-1] for c in chans), "record_segments": segments,
            "metadata_active_on_event": active, "selected": selected, "reason": reason,
        })

    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sel = [r for r in rows if r["selected"]]
    with open(args.out_stations, "w") as f:
        f.write("# Output stations for the Green's-function runs: name lat lon\n"
                "# depth 0 = ground surface (Hercules adds the local topographic elevation).\n"
                f"# Generated by select_stations.py from {Path(args.resp).name} + {Path(args.archive).name}:\n"
                f"# {len(sel)} of {len(rows)} TW (TSMIP) strong-motion stations with HLE/HLN/HLZ records that\n"
                f"# lie inside the {dom.len_north/1e3:.0f} x {dom.len_east/1e3:.0f} km domain "
                f"(origin {dom.lat0}, {dom.lon0}) and >= {args.min_margin_m:.0f} m from its lateral faces.\n"
                f"# {sum(1 for r in sel if r['near_boundary'])} selected stations are within "
                f"{args.flag_margin_m/1e3:.0f} km of a lateral face (see stations_all.csv, near_boundary).\n"
                f"# {sum(1 for r in sel if r['in_model_water'])} selected stations sit on model WATER "
                f"(nearest 500 m material column has surface Vs = 0): "
                f"{' '.join(r['name'] for r in sel if r['in_model_water'])}\n")
        for r in sel:
            f.write(f"{r['name']:<6s} {r['lat']:.6f} {r['lon']:.6f}\n")

    n_in = sum(1 for r in rows if r["inside_domain"])
    print(f"stations with records: {len(rows)}; inside domain: {n_in}; selected: {len(sel)}")
    print(f"  dropped, outside box: {len(rows) - n_in}")
    for r in rows:
        if r["inside_domain"] and not r["selected"]:
            print(f"  dropped {r['name']}: {r['reason']} (x {r['x_north_m']:.0f}, y {r['y_east_m']:.0f})")
    nb = [r for r in sel if r["near_boundary"]]
    print(f"  selected but within {args.flag_margin_m/1e3:.0f} km of a lateral face: {len(nb)}")
    for r in nb:
        print(f"    {r['name']} margin {r['min_lateral_margin_m']:.0f} m")
    wetsel = [r for r in sel if r["in_model_water"]]
    print(f"  selected stations on model water (nearest column Vs=0): {len(wetsel)}; "
          f"with water within 500 m: {sum(1 for r in sel if r['model_water_within_500m'])}")
    if wetsel:
        print("    " + " ".join(r["name"] for r in wetsel))
    multi = [r for r in sel if r["record_segments"] > 1]
    if multi:
        print(f"  selected stations whose records are split into several segments (gaps): "
              f"{', '.join(r['name'] for r in multi)}")
    inactive = [r for r in sel if not r["metadata_active_on_event"]]
    if inactive:
        print(f"  selected stations whose metadata epoch does not cover {args.event_date}: "
              f"{', '.join(r['name'] for r in inactive)}")
    lat = [r["lat"] for r in sel]; lon = [r["lon"] for r in sel]
    print(f"  selected lat {min(lat):.3f}..{max(lat):.3f}, lon {min(lon):.3f}..{max(lon):.3f}; "
          f"x_north {min(r['x_north_m'] for r in sel)/1e3:.1f}..{max(r['x_north_m'] for r in sel)/1e3:.1f} km, "
          f"y_east {min(r['y_east_m'] for r in sel)/1e3:.1f}..{max(r['y_east_m'] for r in sel)/1e3:.1f} km")
    print(f"wrote {args.out_stations} and {args.out_csv}")


if __name__ == "__main__":
    main()
