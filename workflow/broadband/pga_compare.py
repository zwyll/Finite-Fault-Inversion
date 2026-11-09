"""Peak ground acceleration comparison from the compare_bb.py trace files.

PGA H = geometric mean of the E and N peak accelerations, PGA V = vertical peak; ratios synthetic/observed per band,
median over the stations used by compare_bb.py, split at 60 km hypocentral distance. Acceleration = time derivative of
the band-passed velocity (central differences). "full" = whole available band (0.05 Hz to the run's fmax).
usage: pga_compare.py --cases bb4_r16_rs05_dx025_s2 bb4_r16_bp_dx025_s2 --bands 0.05-0.25,...,2.0-4.0 --out pga_bb4.png
"""
import argparse, json
import numpy as np
from scipy.signal import butter, sosfiltfilt
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--cases", nargs="+", required=True)
ap.add_argument("--bands", default="0.05-0.25,0.25-0.5,0.5-1.0,1.0-2.0,2.0-4.0")
ap.add_argument("--fmax", type=float, default=None, help="upper limit of the 'full' band (default: top of the last band)")
ap.add_argument("--window", default="0,100")
ap.add_argument("--out", required=True)
a = ap.parse_args()
bands = [tuple(float(x) for x in b.split("-")) for b in a.bands.split(",")]
fmax = a.fmax or bands[-1][1]
bands_all = [(0.05, fmax)] + bands


def bp(x, dt, lo, hi):
    return sosfiltfilt(butter(4, [lo, hi], btype="bandpass", fs=1 / dt, output="sos"), x, axis=-1)


def pga(x, dt):
    acc = np.gradient(x, dt, axis=-1)
    pk = np.abs(acc).max(axis=-1)
    return float(np.sqrt(pk[0] * pk[1])), float(pk[2])


res = {}
for case in a.cases:
    d = np.load(f"compare_{case}_traces.npz", allow_pickle=True)
    rows = json.load(open(f"compare_{case}.json"))["stations"]
    dist = {r["station"]: r["dist_km"] for r in rows}
    dt = float(d["dt"]); i0, i1 = (int(float(x) / dt) for x in a.window.split(","))
    sta = [str(s) for s in d["stations"]]
    out = []
    for i in d["used"]:
        if not np.any(d["obs"][i]):
            continue
        row = {"station": sta[i], "dist_km": dist.get(sta[i], np.nan)}
        for lo, hi in bands_all:
            if hi > 0.5 / dt * 0.95:
                continue
            o = bp(d["obs"][i], dt, lo, hi)[:, i0:i1]; s = bp(d["v_hercules"][i], dt, lo, hi)[:, i0:i1]
            sh, sv = pga(s, dt); oh, ov = pga(o, dt)
            row[f"{lo:g}-{hi:g}"] = {"pgaH_obs": oh, "pgaH_syn": sh, "pgaV_obs": ov, "pgaV_syn": sv,
                                     "pgaH_ratio": sh / max(oh, 1e-20), "pgaV_ratio": sv / max(ov, 1e-20)}
        out.append(row)
    res[case] = out
    print(f"{case}: {len(out)} stations, dt {dt} s")
    for lo, hi in bands_all:
        key = f"{lo:g}-{hi:g}"
        if key not in out[0]:
            continue
        line = f"  {key:>9s}:"
        for grp, sel in (("all", lambda r: True), ("<60km", lambda r: r["dist_km"] < 60), (">=60km", lambda r: r["dist_km"] >= 60)):
            rr = [r[key] for r in out if sel(r)]
            h = np.array([r["pgaH_ratio"] for r in rr]); v = np.array([r["pgaV_ratio"] for r in rr])
            line += f"  {grp:>6s} n{len(rr):2d} PGA H {np.exp(np.median(np.log(h))):.2f} (logstd {np.std(np.log(h)):.2f}) V {np.exp(np.median(np.log(v))):.2f} (logstd {np.std(np.log(v)):.2f}) |"
        print(line)
json.dump(res, open(a.out.replace(".png", ".json"), "w"), indent=1)

keys = [f"{lo:g}-{hi:g}" for lo, hi in bands_all if f"{lo:g}-{hi:g}" in res[a.cases[-1]][0]]
fig, axs = plt.subplots(len(keys), 2, figsize=(11, 2.6 * len(keys)), sharex=True, squeeze=False)
cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
for j, key in enumerate(keys):
    for c, case in enumerate(a.cases):
        rows = [r for r in res[case] if key in r]
        if not rows:
            continue
        x = [r["dist_km"] for r in rows]
        for k, comp in enumerate(("pgaH_ratio", "pgaV_ratio")):
            y = [r[key][comp] for r in rows]
            axs[j, k].semilogy(x, y, "o" if c else "x", ms=4, color=cols[c % 10], alpha=0.75, label=case)
    for k, lab in enumerate(("PGA H (geomean E,N)", "PGA V")):
        axs[j, k].axhline(1, color="k", lw=0.8); axs[j, k].set_ylim(0.05, 20); axs[j, k].grid(alpha=0.3)
        axs[j, k].set_title(f"{key} Hz: {lab} ratio syn/obs", fontsize=9)
axs[0, 0].legend(fontsize=8)
for k in range(2):
    axs[-1, k].set_xlabel("hypocentral distance [km]")
fig.tight_layout(); fig.savefig(a.out, dpi=120)
print("wrote", a.out)
