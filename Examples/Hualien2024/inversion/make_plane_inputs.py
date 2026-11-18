#!/usr/bin/env python
"""
Build the inversion inputs for one receiver plane of the v2 kernel library.

Reads the plane's rows from the build's subfaults.csv and its metadata from summary.json (make_reciprocity_cases.py
--planes), and writes into --out:
  fault_model.txt      14-line header (strike_deg / dip_deg / hypocentre cell, parsed by the inversion code) + columns
                       index lon lat depth_km ix iy slip_m rake_deg t_rup_s t_rise_s t_fall_s (slip/times 0 for new planes,
                       the USGS values for plane 'usgs'), i.e. the same layout as inversion/fault_model.txt;
  (the engine needs no change for another plane: it reads the grid and the patch size from kernel_manifest.json);
  links to the plane's kernels (green_functions_matrix_1hz.npy, mu_area.npy, kernel_manifest.json, subfault_distances.txt)
  when --kernels is given.
Static GNSS GFs: run gnss/prepare_gnss.py --fault-model <out>/fault_model.txt --strike S --dip D --patch-l-km L --patch-w-km W
--out-dir <out> (the Okada x 1.18 scale was calibrated on the USGS plane; recalibrate against the plane's kernels).
Usage: make_plane_inputs.py --plane sp_nw --summary build_v2/summary.json --subfaults build_v2/subfaults.csv --out runs_v2/prep/sp_nw [--kernels kernels_v2/sp_nw]
"""
import argparse, csv, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--plane", required=True)
ap.add_argument("--summary", default=os.path.join(HERE, "..", "hercules_gf", "build_v2", "summary.json"))
ap.add_argument("--subfaults", default=os.path.join(HERE, "..", "hercules_gf", "build_v2", "subfaults.csv"))
ap.add_argument("--out", required=True)
ap.add_argument("--kernels", default=None, help="kernels_<plane> directory to link (green_functions_matrix_1hz.npy, mu_area.npy, kernel_manifest.json, subfault_distances.txt)")
a = ap.parse_args()

S = json.load(open(a.summary))
meta = S["planes"][a.plane]
rows = [r for r in csv.DictReader(open(a.subfaults)) if r.get("plane", "usgs") == a.plane]
nx, ny = int(meta["nx"]), int(meta["ny"])
assert len(rows) == nx * ny, (len(rows), nx, ny)
rows.sort(key=lambda r: int(r["index"]))
hyp = meta["hypocenter"]
os.makedirs(a.out, exist_ok=True)

hdr = [f"# Hualien 2024 receiver plane '{a.plane}' for sa_inversion_heatbath_GPU_MPI_v2.py ({meta.get('description', '')})",
       f"# {nx * ny} patches = {nx} along strike x {ny} down dip, {meta['dx_km']} km x {meta['dy_km']} km, order: index = (iy-1)*{nx} + (ix-1) + 1",
       f"# source: hercules_gf/build_v2 (make_reciprocity_cases.py --planes planes_v2.json), {os.path.basename(a.subfaults)}",
       f"# strike_deg: {float(meta['strike_deg']):.1f}",
       f"# dip_deg: {float(meta['dip_deg']):.1f}",
       f"# hypocentre cell (ix, iy) = ({hyp['cell_ix_1based']}, {hyp['cell_iy_1based']}) -> patch {(hyp['cell_iy_1based'] - 1) * nx + hyp['cell_ix_1based']}; "
       f"anchor {hyp.get('anchor_source', hyp)}",
       f"# hypocentre lon {hyp['lon']:.4f} lat {hyp['lat']:.4f} depth {hyp.get('depth_km', float('nan')):.2f} km (cell centre)",
       "# depth = patch centre depth below sea level [km]",
       "# the inversion reads this file with skiprows=14, usecols=(1,2,3) -> lon, lat, depth",
       "# columns:",
       "# index  lon  lat  depth_km  ix  iy  slip_m  rake_deg  t_rup_s  t_rise_s  t_fall_s",
       "#", "#", "#"]
assert len(hdr) == 14
with open(os.path.join(a.out, "fault_model.txt"), "w") as f:
    f.write("\n".join(hdr) + "\n")
    for r in rows:
        f.write(f"{int(r['index']):4d} {float(r['lon']):.6f} {float(r['lat']):.6f} {float(r['depth_km']):.6f} {int(r['ix']):3d} {int(r['iy']):3d} "
                f"{float(r['slip_m']):.6f} {float(r['rake_deg']):.4f} {float(r['t_rup_s']):.4f} {float(r['t_rise_s']):.4f} {float(r['t_fall_s']):.4f}\n")
print(f"wrote {a.out}/fault_model.txt ({len(rows)} patches, strike {meta['strike_deg']} dip {meta['dip_deg']}, hypocentre cell {hyp['cell_ix_1based']},{hyp['cell_iy_1based']})")

for f in ("forward_check.py", "smoke_test.py", "plot_model.py"):
    subprocess.run(["cp", os.path.join(HERE, f), a.out], check=True)
if a.kernels:
    for f in ("green_functions_matrix_1hz.npy", "mu_area.npy", "kernel_manifest.json", "subfault_distances.txt"):
        src = os.path.abspath(os.path.join(a.kernels, f)); dst = os.path.join(a.out, f)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)
    print(f"linked kernels from {a.kernels}")
print("next: gnss/prepare_gnss.py --fault-model", os.path.join(a.out, "fault_model.txt"), f"--strike {meta['strike_deg']} --dip {meta['dip_deg']} --patch-l-km {meta['dx_km']} --patch-w-km {meta['dy_km']} --out-dir {a.out} --exclude TUNM SLI1 DNFU --tag _{a.plane}")
