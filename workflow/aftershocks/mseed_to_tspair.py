#!/usr/bin/env python
"""
Convert the GDMS multi-event MiniSEED export (one file per event, all TSMIP stations) into the per-event TSPAIR
ASCII layout that process_tsmip.py reads (TW.<sta>.10.<ch>.D.<yyyy>.<ddd>.<hhmmss>.xy, one file per segment),
keeping only the stations listed in --stations.
  python -I aftershocks/mseed_to_tspair.py --mseed <file.mseed> --out <event dir> --stations aftershocks/stations_84_comma.txt
"""
import argparse, os
import obspy
ap = argparse.ArgumentParser()
ap.add_argument("--mseed", required=True); ap.add_argument("--out", required=True); ap.add_argument("--stations", required=True)
a = ap.parse_args()
keep = set(open(a.stations).read().strip().split(","))
st = obspy.read(a.mseed)
os.makedirs(a.out, exist_ok=True)
n = 0; stas = set()
for tr in st:
    if tr.stats.station not in keep:
        continue
    s = tr.stats; t0 = s.starttime
    name = f"{s.network}.{s.station}.{s.location}.{s.channel}.D.{t0.year}.{t0.julday:03d}.{t0.strftime('%H%M%S')}.xy"
    tr.write(os.path.join(a.out, name), format="TSPAIR")
    n += 1; stas.add(s.station)
print(f"{os.path.basename(a.mseed)}: wrote {n} TSPAIR files for {len(stas)} of {len(keep)} stations -> {a.out}; missing: {sorted(keep - stas)}")
