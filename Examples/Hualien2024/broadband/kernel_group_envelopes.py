#!/usr/bin/env python
"""Which part of the fault produces the late energy? Synthesise the 74-station velocity of a fine rupture with the 1 Hz
reciprocity kernels (exact 3-D model, <= 1 Hz), separately for groups of coarse patches, and compare the median
0.5-1 Hz envelopes and 5-95 % durations of the groups with the observed. Usage: python kernel_group_envelopes.py <rupture_dir> <tag>"""
import os, sys, json, numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert, fftconvolve
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the inversion workspace; this script is in <workspace>/broadband
sys.path.insert(0, root + "/broadband"); from gen_rupture import liu_stf
rdir, tag = sys.argv[1], sys.argv[2]
m = json.load(open(f"{root}/runs_v2/run16_smear/d_smear7/kernel_manifest.json")); ns, nc, nt, dt = m["n_stations"], m["n_components"], m["n_points"], m["dt_s"]
G = np.load(f"{root}/kernels_v2/usgs/green_functions_matrix_1hz.npy", mmap_mode="r"); kst = list(m["station_order"])
r = np.load(f"{rdir}/rupture.npz", allow_pickle=True); slip, rake, trup, rise, kept = r["slip"], r["rake"], r["trup"], r["rise"], r["kept"].astype(bool)
n_sub = int(r["n_sub"]); nx = ny = 15; A_p = (7e3) ** 2; a_f = (float(r["dx_km"]) * 1e3) ** 2
t = np.arange(nt) * dt
# effective slip-rate functions per coarse patch (strike-slip, dip-slip components), sampled at dt
srf = np.zeros((ny, nx, 2, nt))
for j in range(ny):
    for i in range(nx):
        sl = (slice(j * n_sub, (j + 1) * n_sub), slice(i * n_sub, (i + 1) * n_sub))
        for D, rk, t0, tau, k in zip(slip[sl].ravel(), rake[sl].ravel(), trup[sl].ravel(), rise[sl].ravel(), kept[sl].ravel()):
            if not k: continue
            tl, s = liu_stf(float(tau), dt); s = s / (np.sum(s) * dt)        # unit integral
            i0 = int(round(t0 / dt)); n = min(len(s), nt - i0)
            if n <= 0: continue
            w = a_f / A_p * D
            srf[j, i, 0, i0:i0 + n] += w * np.cos(np.radians(rk)) * s[:n]
            srf[j, i, 1, i0:i0 + n] += w * np.sin(np.radians(rk)) * s[:n]
groups = {"all": np.ones((ny, nx), bool)}
rows = np.arange(ny)[:, None] * np.ones((1, nx), int); cols = np.arange(nx)[None, :] * np.ones((ny, 1), int)
groups["shallow rows 0-5 (w<42 km, z<39 km)"] = rows <= 5
groups["deep rows 6-14 (w>42 km, z>39 km)"] = rows >= 6
groups["asperity cols 5-11 rows 2-8"] = (cols >= 5) & (cols <= 11) & (rows >= 2) & (rows <= 8)
groups["SW cols 0-4"] = cols <= 4
groups["NE cols 12-14"] = cols >= 12
groups["trup<20 s patches"] = r["trup_coarse"] < 20
groups["trup>=20 s patches"] = r["trup_coarse"] >= 20
V = {}
for gname, msk in groups.items():
    v = np.zeros(ns * nc * nt)
    for j in range(ny):
        for i in range(nx):
            if not msk[j, i]: continue
            p = j * nx + i
            for mech in range(2):
                col = np.asarray(G[:, 2 * p + mech]).reshape(ns * nc, nt)
                v += fftconvolve(col, srf[j, i, mech][None, :], mode="full", axes=1)[:, :nt].ravel()
    V[gname] = v.reshape(ns, nc, nt)
    print("synthesised", gname, flush=True)
np.savez(f"kernel_groups_{tag}.npz", **{k.replace(" ", "_"): v for k, v in V.items()}, stations=np.array(kst), dt=dt)
# compare with the observed (compare traces npz has obs in the same station order? check) 
O = np.load(f"{root}/broadband/compare_bb2_r16_rs05_dx05_traces.npz"); assert list(O["stations"]) == kst; used = O["used"]; obs = O["obs"]
def bp(x, f1, f2):
    sos = butter(4, [f1, f2], btype="band", fs=1 / dt, output="sos"); return sosfiltfilt(sos, x, axis=-1)
def env(x):
    e = np.sqrt(np.sum(np.abs(hilbert(x, axis=-1)) ** 2, axis=1)); k = int(2 / dt); return np.array([np.convolve(q, np.ones(k) / k, "same") for q in e])
def dur(x):
    e = np.cumsum(np.sum(x ** 2, 0)); e /= e[-1]; return (np.searchsorted(e, .95) - np.searchsorted(e, .05)) * dt
f1, f2 = 0.5, 1.0
eo = env(bp(obs[used], f1, f2)); peak_o = eo.max(1, keepdims=True)
print(f"\n{f1}-{f2} Hz, {len(used)} stations: median envelope / observed peak at t = 30..100 s; 5-95 % duration (obs {np.median([dur(x) for x in bp(obs[used], f1, f2)]):.0f} s)")
print("group".ljust(40), " ".join(f"{T:>5d}" for T in range(30, 101, 10)), "  dur_syn  energy share")
E_all = np.sum(bp(V["all"][used], f1, f2) ** 2)
for gname, v in V.items():
    x = bp(v[used], f1, f2); e = np.median(env(x) / peak_o, 0)
    print(gname.ljust(40), " ".join(f"{e[int(T / dt)]:5.3f}" for T in range(30, 101, 10)), f"  {np.median([dur(y) for y in x]):5.0f} s   {np.sum(x ** 2) / E_all:5.2f}")
e = np.median(eo / peak_o, 0); print("OBSERVED".ljust(40), " ".join(f"{e[int(T / dt)]:5.3f}" for T in range(30, 101, 10)))
