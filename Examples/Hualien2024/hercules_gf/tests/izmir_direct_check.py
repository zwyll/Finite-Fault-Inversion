#!/usr/bin/env python3
"""
Cross-check of assemble_gf.py's kernel math on the completed Izmir reciprocity
library (Horizon job 57929) against its direct 160-patch SRFH run (job 57990).

Reconstructs the 6 surface stations' displacement and velocity from the
strain kernels with the ORIGINAL per-patch slip histories (121-301 samples at
0.02 s, onsets 0.4-19.8 s), using exactly the pipeline of assemble_gf.py:
    K_mkn(t) = (mu_n A_n / F0) v6(strike_eff_n, dip_n, rake_n) . eps6_mkn(t)
    u_mk(t_i) = sum_n sum_j [D_n(t_{j+1}) - D_n(t_j)] K_mkn(t_{i-j})
and compares with the direct run (acceptance used for Izmir: < 1 % relative
L2 after a common 1 Hz low-pass).  Also compares the sorted sets of effective
strikes and rigidities Hercules printed for the direct run ([SRC DEBUG SRFH])
with the values the pipeline derives (convergence formula, station_mediums).

Run on Horizon:  <pygmt python> tests/izmir_direct_check.py   (from recip_runs/)
"""
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assemble_gf import v6_from_sdr, read_station_columns, read_mediums, rel_l2, lowpass, STRAIN_COLS, DISP_COLS, VEL_COLS  # noqa: E402
from make_reciprocity_cases import Domain  # noqa: E402

LIB = Path("/scratch/<group>/<user>/hercules/Izmir_reciprocity_inversion_20261015_1hz")
VAL = Path("/scratch/<group>/<user>/hercules/Izmir_reciprocity_validation_20261015")
STATIONS = ["TK3513", "TK3514", "TK3518", "TK3520", "TK3522", "TK3526"]
F0, DT, NT, N = 1.0e12, 0.015, 6667, 160
CACHE = ROOT / "tests" / "cache_izmir"
CACHE.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---- direct-run source model -------------------------------------------------
src = VAL / "direct" / "inputfiles" / "sourcefiles"
coords = np.loadtxt(src / "coords.in")          # lon lat depth
strike = np.loadtxt(src / "strike.in")
dip = np.loadtxt(src / "dip.in")
rake = np.loadtxt(src / "rake.in")
slip = np.loadtxt(src / "slip.in")
area = np.loadtxt(src / "area.in")
toks = (src / "slipfunction.in").read_text().split()
blocks, i = [], 0
while i < len(toks):
    n = int(float(toks[i])); tinit = float(toks[i + 1]); dts = float(toks[i + 2])
    blocks.append((tinit, dts, np.array([float(v) for v in toks[i + 3:i + 3 + n]])))
    i += 3 + n
assert len(blocks) == N == len(coords)

ptxt = (LIB / "cases" / "TK3513_X" / "inputfiles" / "parameters.in").read_text()
def pkey(k):
    return float(re.search(r"^[ \t]*" + k + r"[ \t]*=[ \t]*(\S+)", ptxt, re.M).group(1))
dom = Domain(pkey("region_origin_latitude_deg"), pkey("region_origin_longitude_deg"),
             pkey("region_length_north_m"), pkey("region_length_east_m"), pkey("region_depth_deep_m"),
             pkey("topographybase_zcoord"))
conv = np.array([dom.convergence_deg(lat, lon) for lon, lat, _ in coords])
strike_eff = strike + conv
log(f"UTM zone {dom.zone}; convergence at patches {conv.min():+.4f}..{conv.max():+.4f} deg")

# ---- Hercules' own effective strikes / rigidities for the direct run ----------
logtxt = ""
for p in (VAL / "direct" / "run.e57990", VAL / "direct.e57990"):
    if p.exists():
        logtxt += p.read_text(errors="replace")
dbg = re.findall(r"\[SRC DEBUG SRFH\] rank=\d+ eindex=\d+\s+mu=([-+0-9.eE]+)\s+area=([-+0-9.eE]+)\s+maxSlip=([-+0-9.eE]+).*?strike=([-+0-9.eE]+)\s+dip=([-+0-9.eE]+)\s+rake=([-+0-9.eE]+)", logtxt)
report = {}
if dbg:
    d = np.array(dbg, dtype=float)
    report["n_src_debug"] = len(d)
    report["strike_eff_sorted_maxdiff_deg"] = float(np.max(np.abs(np.sort(d[:, 3]) - np.sort(strike_eff))))
    report["slip_sorted_maxdiff_m"] = float(np.max(np.abs(np.sort(d[:, 2]) - np.sort(slip))))
    report["rake_sorted_maxdiff_deg"] = float(np.max(np.abs(np.sort(d[:, 5] % 360) - np.sort(rake % 360))))
    log(f"[SRC DEBUG] {len(d)} sources: sorted effective strike max diff {report['strike_eff_sorted_maxdiff_deg']:.2e} deg, "
        f"slip {report['slip_sorted_maxdiff_m']:.2e} m, rake {report['rake_sorted_maxdiff_deg']:.2e} deg")
    dbg_mu_sorted = np.sort(d[:, 0])
else:
    log("no [SRC DEBUG SRFH] lines found for the direct run")
    dbg_mu_sorted = None

# ---- slip increments on the 0.015 s grid ---------------------------------------
t = np.arange(NT) * DT
D = np.zeros((N, NT))
for n, (tinit, dts, s) in enumerate(blocks):
    D[n] = slip[n] * np.interp(t - tinit, np.arange(len(s)) * dts, s, left=0.0, right=s[-1])
dD = np.diff(D, axis=1)                                    # (N, NT-1)
nfft = 1 << int(math.ceil(math.log2(2 * NT)))
dD_f = np.fft.rfft(dD, n=nfft, axis=1)
log(f"total moment-weighted slip {np.sum(D[:, -1] * area):.3e} m^3; nfft {nfft}")


def load_case(case):
    npz = CACHE / f"{case}.npz"
    if npz.exists():
        z = np.load(npz)
        return z["eps"].astype(np.float64), z["mu"]
    cdir = LIB / "cases" / case / "outputfiles" / "stations"
    eps = np.zeros((N, 6, NT))
    for n in range(N):
        _, e = read_station_columns(cdir / f"station.{n}", STRAIN_COLS)
        eps[n] = e[:, :NT]
    med = read_mediums(cdir / "station_mediums.txt")
    mu = np.array([med[n]["rho"] * med[n]["vs"] ** 2 for n in range(N)])
    np.savez(npz, eps=eps.astype(np.float32), mu=mu)
    return eps, mu


results = []
worst_lp = 0.0
for m, st in enumerate(STATIONS):
    f = VAL / "direct" / "outputfiles" / "stations" / f"station.{m}"
    _, u_d = read_station_columns(f, DISP_COLS)
    _, v_d = read_station_columns(f, VEL_COLS)
    u_d, v_d = u_d[:, :NT], v_d[:, :NT]
    for ik, k in enumerate("XYZ"):
        t0 = time.time()
        eps, mu = load_case(f"{st}_{k}")
        if dbg_mu_sorted is not None and ik == 0 and m == 0:
            report["mu_sorted_maxreldiff"] = float(np.max(np.abs(dbg_mu_sorted - np.sort(mu)) / dbg_mu_sorted))
            log(f"receiver rigidities vs direct-run source rigidities (sorted): max rel diff {report['mu_sorted_maxreldiff']:.2e}")
        v6 = np.array([v6_from_sdr(strike_eff[n], dip[n], rake[n]) for n in range(N)])
        K = (mu * area / F0)[:, None] * np.einsum("nc,nct->nt", v6, eps)        # (N, NT)
        u = np.fft.irfft(np.sum(np.fft.rfft(K, n=nfft, axis=1) * dD_f, axis=0), n=nfft)[:NT]
        v = np.gradient(u, DT)
        r = {"station": st, "comp": k,
             "l2_u_raw": rel_l2(u_d[ik], u), "l2_v_raw": rel_l2(v_d[ik], v),
             "l2_u_lp1hz": rel_l2(lowpass(u_d[ik], DT), lowpass(u, DT)),
             "l2_v_lp1hz": rel_l2(lowpass(v_d[ik], DT), lowpass(v, DT)),
             "peak_u_direct": float(np.max(np.abs(u_d[ik]))), "peak_u_recon": float(np.max(np.abs(u))),
             "peak_v_direct": float(np.max(np.abs(v_d[ik]))), "peak_v_recon": float(np.max(np.abs(v)))}
        results.append(r)
        worst_lp = max(worst_lp, r["l2_u_lp1hz"], r["l2_v_lp1hz"])
        log(f"{st} {k}: L2 u raw {r['l2_u_raw']:.4f} lp {r['l2_u_lp1hz']:.4f} | v raw {r['l2_v_raw']:.4f} lp {r['l2_v_lp1hz']:.4f} | "
            f"peak u {r['peak_u_direct']:.3e}/{r['peak_u_recon']:.3e} v {r['peak_v_direct']:.3e}/{r['peak_v_recon']:.3e} ({time.time()-t0:.0f} s)")
report["traces"] = results
report["worst_l2_lowpass1hz"] = worst_lp
(ROOT / "tests" / "izmir_direct_check.json").write_text(json.dumps(report, indent=2) + "\n")
log(f"worst relative L2 after 1 Hz low-pass over 18 displacement + 18 velocity traces: {worst_lp:.4f} -> {'PASS' if worst_lp < 0.01 else 'CHECK'}")
