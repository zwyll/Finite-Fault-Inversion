#!/usr/bin/env python3
"""Post-run integrity check for one Hualien 2024 reciprocity case (stdlib only).

usage: check_case.py <case_dir> <jobid> [meshgen|import]

FORCE cases (type_of_source = force): every receiver file station.N must exist,
be (nearly) full length, finite, non-zero and have the strain columns; every
receiver must be an elastic (non-pressure) station located, per
station_mediums.txt, at x/y within 5 m and solver Z within 1 m of the
positions in ../../receivers.csv (i.e. topographybase_zcoord + USGS depth);
the applied force vector ([SRC DEBUG FORCE]) must match source.in.
SRFH validation case: station files hold displacement + velocity at the
seismic stations; the [SRC DEBUG SRFH] line gives mu, area, slip and the
effective strike/dip/rake that are recorded for assemble_gf.py --validate.
Writes completion.<jobid>.json always and completion.json on PASS; exit 1 on FAIL.
"""
import csv
import json
import math
import re
import sys
import time
from pathlib import Path

case_dir = Path(sys.argv[1]).resolve()
jobid = sys.argv[2] if len(sys.argv) > 2 else "nojob"
mode = sys.argv[3] if len(sys.argv) > 3 else "unknown"
root = case_dir.parent.parent
problems = []

ptxt = (case_dir / "inputfiles" / "parameters.in").read_text()
stxt = (case_dir / "inputfiles" / "sourcefiles" / "source.in").read_text()


def key(text, k, default=None):
    m = re.search(r"^[ \t]*" + re.escape(k) + r"[ \t]*=[ \t]*(\S+)", text, re.M)
    if not m:
        if default is None:
            raise SystemExit(f"{k} not found")
        return default
    return m.group(1)


def yes(text, k):
    return key(text, k, "no").lower() == "yes"


kind = key(stxt, "type_of_source").lower()
nst = int(key(ptxt, "number_output_stations"))
end_t = float(key(ptxt, "simulation_end_time_sec"))
dt = float(key(ptxt, "simulation_delta_time_sec"))
rate = int(key(ptxt, "output_stations_print_rate"))
topo_base = float(key(ptxt, "topographybase_zcoord"))
expected_rows = int(round(end_t / (dt * rate))) + 1
min_rows = int(0.98 * expected_rows)
expected_cols = 1 + 3 + 3 * yes(ptxt, "print_station_velocities") + 3 * yes(ptxt, "print_station_accelerations") \
    + 6 * yes(ptxt, "print_station_strains") + 6 * yes(ptxt, "print_station_stresses")

# ---------------- station files ----------------
stations = []
for i in range(nst):
    f = case_dir / "outputfiles" / "stations" / f"station.{i}"
    if not f.exists():
        problems.append(f"missing {f.name}")
        continue
    n, maxabs, ncols, nonfinite, header, badcols = 0, 0.0, None, False, None, 0
    with open(f) as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            try:
                vals = [float(v) for v in parts]
            except ValueError:
                if header is None:
                    header = s
                continue
            if ncols is None:
                ncols = len(vals)
            elif len(vals) != ncols:
                badcols += 1
            n += 1
            for v in vals[1:]:
                if not math.isfinite(v):
                    nonfinite = True
                elif abs(v) > maxabs:
                    maxabs = abs(v)
    if n < min_rows:
        problems.append(f"{f.name}: {n} rows < {min_rows}")
    if ncols != expected_cols or badcols:
        problems.append(f"{f.name}: {ncols} columns (expected {expected_cols}), {badcols} ragged rows")
    if nonfinite:
        problems.append(f"{f.name}: non-finite values")
    if maxabs == 0.0:
        problems.append(f"{f.name}: all zeros")
    stations.append({"file": f.name, "rows": n, "cols": ncols, "max_abs": maxabs})
if stations and stations[0].get("rows"):
    pass

# ---------------- station_mediums.txt vs expected positions ----------------
mediums = {}
mfile = case_dir / "outputfiles" / "stations" / "station_mediums.txt"
if mfile.exists():
    for line in mfile.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split()
        mediums[int(p[0])] = {"medium": p[1], "pressure": p[2], "x": float(p[6]), "y": float(p[7]), "z": float(p[8]),
                              "h_m": float(p[12]), "vp": float(p[13]), "vs": float(p[14]), "rho": float(p[15])}
else:
    problems.append("station_mediums.txt missing")

if kind == "force":
    exp_rows = list(csv.DictReader(open(root / "receivers.csv")))
    exp = {int(r["receiver_index"]): (float(r["x_north_m"]), float(r["y_east_m"]), float(r["expected_z_solver_m"])) for r in exp_rows}
else:
    exp_rows = list(csv.DictReader(open(root / "stations.csv")))
    exp = {int(r["station_index"]): (float(r["x_north_m"]), float(r["y_east_m"]), topo_base - float(r["topo_height_m"])) for r in exp_rows}
if len(exp) != nst:
    problems.append(f"expected-position table has {len(exp)} rows, parameters.in lists {nst} stations")
max_dxy, max_dz, n_bad_medium = 0.0, 0.0, 0
for i in range(nst):
    m = mediums.get(i)
    if m is None:
        if mediums:
            problems.append(f"station {i} absent from station_mediums.txt")
        continue
    if m["medium"] != "elastic" or m["pressure"] != "no":
        n_bad_medium += 1
    if i in exp:
        ex, ey, ez = exp[i]
        max_dxy = max(max_dxy, math.hypot(m["x"] - ex, m["y"] - ey))
        max_dz = max(max_dz, abs(m["z"] - ez))
if n_bad_medium:
    problems.append(f"{n_bad_medium} stations are not elastic solid receivers (strain/velocity not written there)")
if max_dxy > 5.0:
    problems.append(f"station x/y deviate from the planned positions by up to {max_dxy:.2f} m")
if max_dz > 1.0:
    problems.append(f"station Z deviates from topographybase_zcoord + planned depth by up to {max_dz:.2f} m")

# ---------------- solver logs ----------------
logs = ""
for name in (f"run.o{jobid}", f"run.e{jobid}"):
    p = case_dir / name
    if p.exists():
        logs += p.read_text(errors="replace")
m = re.search(r"TOTAL WALL CLOCK\s*:\s*([0-9.]+)", logs)
wall = float(m.group(1)) if m else None
if wall is None:
    problems.append("solver timing summary (TOTAL WALL CLOCK) not found in run logs")

src = None
if kind == "force":
    m = re.search(r"\[SRC DEBUG FORCE\][^\n]*?forceVec=\(([-+0-9.eE]+),([-+0-9.eE]+),([-+0-9.eE]+)\)", logs)
    if m:
        fvec = [float(v) for v in m.groups()]
        want = [float(key(stxt, k)) for k in ("force_x_n", "force_y_n", "force_z_n")]
        if any(abs(a - b) > 1e-6 * max(1.0, abs(b)) for a, b in zip(fvec, want)):
            problems.append(f"applied force {fvec} != source.in {want}")
        src = {"force_vec_n": fvec}
    else:
        problems.append("no [SRC DEBUG FORCE] line: force not located in the mesh (or HERCULES_SRC_DEBUG unset)")
else:
    m = re.search(r"\[SRC DEBUG SRFH\][^\n]*?mu=([-+0-9.eE]+)\s+area=([-+0-9.eE]+)\s+maxSlip=([-+0-9.eE]+)[^\n]*?"
                  r"strike=([-+0-9.eE]+)\s+dip=([-+0-9.eE]+)\s+rake=([-+0-9.eE]+)", logs)
    if m:
        mu, area, slip, strike, dip, rake = (float(v) for v in m.groups())
        src = {"mu_Pa": mu, "area_m2": area, "slip_m": slip, "M0_Nm": mu * area * slip,
               "effective_strike_deg": strike, "dip_deg": dip, "rake_deg": rake}
    else:
        problems.append("no [SRC DEBUG SRFH] line: source not located in the mesh (or HERCULES_SRC_DEBUG unset)")

mesh = root / "shared" / "mesh.e"
result = {
    "case": case_dir.name, "kind": kind, "jobid": jobid, "mode": mode,
    "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "wall_clock_s": wall, "expected_rows": expected_rows, "expected_cols": expected_cols,
    "station_dt_s": dt * rate, "n_stations": nst,
    "max_station_xy_deviation_m": max_dxy, "max_station_z_deviation_m": max_dz,
    "source_applied": src,
    "mesh": {"size": mesh.stat().st_size, "mtime": int(mesh.stat().st_mtime)} if mesh.exists() else None,
    "stations": stations, "problems": problems,
}
(case_dir / f"completion.{jobid}.json").write_text(json.dumps(result, indent=2) + "\n")
if problems:
    print(f"FAIL: {case_dir.name}: " + "; ".join(problems[:12]) + (" ..." if len(problems) > 12 else ""), flush=True)
    sys.exit(1)
(case_dir / "completion.json").write_text(json.dumps(result, indent=2) + "\n")
print(f"PASS: {case_dir.name} ({kind}): {nst} finite full-length records, positions within {max_dxy:.2f} m / {max_dz:.2f} m, "
      f"wall {wall:.0f} s, source {src}", flush=True)
