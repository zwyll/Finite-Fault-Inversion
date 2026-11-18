#!/usr/bin/env python
"""
Coseismic GNSS offsets for the two Ridgecrest events from the NGL final 5-minute solutions (IGS14 kenv).
For every NGL station within --max-dist km of the fault centre: download <STA>.2019.kenv.zip (once), read days
184-188, and for each event take median(post window) - median(pre window) of the e/n/v-ref columns.
Windows: pre = [t0 - pre_h, t0 - 5 min], post = [t0 + 10 min, t0 + post_h]; the M6.4 post window ends before the M7.1.
Uncertainty = 1.4826 * sqrt(MAD_pre^2/n_pre + MAD_post^2/n_post), floored at 1 mm H / 3 mm V (formal sigmas kept too).
Output: ngl_offsets_<event>.txt (name lon lat dE dN dU sE sN sU n_pre n_post dist_km), both in metres, + a vector map.
Usage: ngl_kenv_offsets.py [--max-dist 150] [--pre-h 3] [--post-h 3]
"""
import argparse, datetime, gzip, io, math, os, sys, time, urllib.request, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVENTS = {"m64": ("2019-07-04T17:33:49", 35.7053, -117.5038), "m71": ("2019-07-06T03:19:53", 35.7695, -117.5993)}
J2000 = datetime.datetime(2000, 1, 1, 12, 0, 0)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--stations", default=os.path.join(HERE, "ngl_stations_200km.txt")); ap.add_argument("--max-dist", type=float, default=150.0)
ap.add_argument("--pre-h", type=float, default=3.0); ap.add_argument("--post-h", type=float, default=3.0)
ap.add_argument("--download-dir", default=os.path.join(HERE, "ngl_kenv_download")); ap.add_argument("--min-epochs", type=int, default=12)
a = ap.parse_args()
os.makedirs(a.download_dir, exist_ok=True)
sta = [l.split() for l in open(a.stations) if not l.startswith("#")]
sta = [(s[0], float(s[1]), float(s[2]), float(s[4])) for s in sta if float(s[4]) <= a.max_dist]
print(f"{len(sta)} NGL stations within {a.max_dist:.0f} km", flush=True)


def fetch(name):
    f = os.path.join(a.download_dir, f"{name}.2019.kenv.zip")
    if os.path.exists(f) and os.path.getsize(f) > 1000: return f
    url = f"https://geodesy.unr.edu/gps_timeseries/IGS14/kenv/{name}/{name}.2019.kenv.zip"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(f + ".part", "wb") as o: o.write(r.read())
            os.replace(f + ".part", f); return f
        except Exception as e:
            err = e; time.sleep(2)
    print(f"  {name}: download failed ({err})", flush=True); return None


def read_days(zpath, doys=(184, 185, 186, 187, 188)):
    z = zipfile.ZipFile(zpath); rows = []
    for n in z.namelist():
        try: doy = int(n.split(".")[2])
        except Exception: continue
        if doy not in doys: continue
        txt = gzip.decompress(z.read(n)).decode(errors="replace") if n.endswith(".gz") else z.read(n).decode(errors="replace")
        for l in txt.splitlines()[1:]:
            p = l.split()
            if len(p) < 17: continue
            rows.append([float(p[1]), float(p[8]), float(p[9]), float(p[10]), float(p[14]), float(p[15]), float(p[16])])
    return np.array(rows) if rows else np.zeros((0, 7))


def offsets(D, t0):
    pre = (D[:, 0] >= t0 - a.pre_h * 3600) & (D[:, 0] <= t0 - 300)
    post = (D[:, 0] >= t0 + 600) & (D[:, 0] <= t0 + a.post_h * 3600)
    if pre.sum() < a.min_epochs or post.sum() < a.min_epochs: return None
    P, Q = D[pre, 1:4], D[post, 1:4]
    d = np.median(Q, 0) - np.median(P, 0)
    mad = lambda X: 1.4826 * np.median(np.abs(X - np.median(X, 0)), 0)
    s = np.sqrt(mad(P) ** 2 / pre.sum() + mad(Q) ** 2 / post.sum())
    s = np.maximum(s, [0.001, 0.001, 0.003])
    return d, s, int(pre.sum()), int(post.sum())


out = {k: [] for k in EVENTS}
for i, (name, lat, lon, dist) in enumerate(sta):
    z = fetch(name)
    if z is None: continue
    try: D = read_days(z)
    except Exception as e: print(f"  {name}: unreadable ({e})", flush=True); continue
    msg = []
    for ev, (tstr, _, _) in EVENTS.items():
        t0 = (datetime.datetime.fromisoformat(tstr) - J2000).total_seconds()
        r = offsets(D, t0)
        if r is None: msg.append(f"{ev}: n/a"); continue
        d, s, n1, n2 = r
        out[ev].append((name, lon, lat, *d, *s, n1, n2, dist)); msg.append(f"{ev}: dE {d[0]*1000:7.1f} dN {d[1]*1000:7.1f} dU {d[2]*1000:7.1f} mm (n {n1}/{n2})")
    print(f"[{i+1}/{len(sta)}] {name} {dist:5.1f} km  " + " | ".join(msg), flush=True)

for ev, rows in out.items():
    rows.sort(key=lambda r: r[-1])
    with open(os.path.join(HERE, f"ngl_offsets_{ev}.txt"), "w") as f:
        f.write(f"# NGL IGS14 5-min (kenv) coseismic offsets, {ev}: origin {EVENTS[ev][0]} UTC; pre [-{a.pre_h:g} h, -5 min], post [+10 min, +{a.post_h:g} h]; medians; metres\n")
        f.write("# name lon lat dE dN dU sE sN sU n_pre n_post dist_km\n")
        for r in rows: f.write(f"{r[0]} {r[1]:.5f} {r[2]:.5f} {r[3]:.4f} {r[4]:.4f} {r[5]:.4f} {r[6]:.4f} {r[7]:.4f} {r[8]:.4f} {r[9]} {r[10]} {r[11]:.1f}\n")
    print(ev, len(rows), "stations written", flush=True)

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    lat0, lon0 = 35.77, -117.60; kx = 111.2 * math.cos(math.radians(lat0)); ky = 111.2
    fig, ax = plt.subplots(1, 2, figsize=(15, 7.5))
    npz = os.path.join(HERE, "..", "..", "Fault_geometry", "cfm_ridgecrest_summary.npz")
    tr = np.load(npz) if os.path.exists(npz) else None
    for pan, ev in zip(ax, EVENTS):
        rows = np.array([r[1:9] for r in out[ev]], float)
        if tr is not None:
            for k in {n.split("/")[0] for n in tr.files}:
                if k.startswith("SNFA-LLFZ-2019"): continue
                la, lo, dp = tr[k + "/lat"], tr[k + "/lon"], tr[k + "/depth_km"]; m = dp <= 1
                pan.plot((lo[m] - lon0) * kx, (la[m] - lat0) * ky, ".", ms=1.5, color="0.4")
        if len(rows):
            x, y = (rows[:, 0] - lon0) * kx, (rows[:, 1] - lat0) * ky
            sc = 100.0 if ev == "m71" else 300.0  # km per metre of offset
            pan.quiver(x, y, rows[:, 2] * sc, rows[:, 3] * sc, angles="xy", scale_units="xy", scale=1, color="tab:red", width=0.003)
            pan.scatter(x, y, c=rows[:, 4] * 1000, cmap="coolwarm", vmin=-100 if ev == "m71" else -30, vmax=100 if ev == "m71" else 30, s=30, edgecolor="k", lw=0.3, zorder=3)
            pan.quiver(-130, -130, (0.5 if ev == "m71" else 0.1) * sc, 0, angles="xy", scale_units="xy", scale=1, color="k", width=0.003)
            pan.text(-130, -124, "0.5 m" if ev == "m71" else "0.1 m", fontsize=8)
        pan.set_xlim(-a.max_dist, a.max_dist); pan.set_ylim(-a.max_dist, a.max_dist); pan.set_aspect("equal"); pan.grid(alpha=0.3)
        pan.set_title(f"{ev}: NGL 5-min horizontal offsets (colour = vertical, mm)"); pan.set_xlabel("km east"); pan.set_ylabel("km north")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "ngl_offsets_map.png"), dpi=130); print("wrote ngl_offsets_map.png")
except Exception as e:
    print("figure skipped:", e)
