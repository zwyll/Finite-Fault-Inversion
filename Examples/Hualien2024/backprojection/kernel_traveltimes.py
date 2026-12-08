#!/usr/bin/env python
"""S travel-time table from the reciprocity kernels (exact 3-D model, 1 Hz): for every patch (225) and station (84),
the envelope of the 3-component velocity response (strike-slip and dip-slip mechanisms summed in power) is picked for
(a) the time of its peak and (b) the onset (first exceedance of 20 % of the peak). Output kernel_traveltimes.npz."""
import json, os, numpy as np, sys
from scipy.signal import hilbert
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the inversion workspace; this script is in <workspace>/backprojection
m = json.load(open(f"{root}/runs_v2/run16_smear/d_smear7/kernel_manifest.json"))
ns, nc, nt, dt, npf = m["n_stations"], m["n_components"], m["n_points"], m["dt_s"], m["n_subfaults"]
G = np.load(f"{root}/kernels_v2/usgs/green_functions_matrix_1hz.npy", mmap_mode="r")
print("kernel", G.shape, flush=True)
t = np.arange(nt) * dt
T_peak = np.zeros((npf, ns)); T_on = np.zeros((npf, ns)); T_on10 = np.zeros((npf, ns)); A_peak = np.zeros((npf, ns))
for p in range(npf):
    cols = np.asarray(G[:, 2 * p:2 * p + 2])                      # (2016000, 2)
    v = cols.reshape(ns, nc, nt, 2)                                # station, comp, time, mech
    e = np.sqrt(np.sum(np.abs(hilbert(v, axis=2)) ** 2, axis=(1, 3)))   # (ns, nt) envelope summed over comps & mechs
    k = int(2.0 / dt); e = np.apply_along_axis(lambda x: np.convolve(x, np.ones(k) / k, "same"), 1, e)
    ip = e.argmax(1); T_peak[p] = t[ip]; A_peak[p] = e[np.arange(ns), ip]
    for s in range(ns):
        above = np.where(e[s, :ip[s] + 1] >= 0.2 * e[s, ip[s]])[0]; T_on[p, s] = t[above[0]] if len(above) else np.nan
        above = np.where(e[s, :ip[s] + 1] >= 0.1 * e[s, ip[s]])[0]; T_on10[p, s] = t[above[0]] if len(above) else np.nan
    if p % 25 == 0: print(f"patch {p}: median peak {np.median(T_peak[p]):.1f} s, onset20 {np.median(T_on[p]):.1f} s", flush=True)
np.savez("kernel_traveltimes.npz", T_peak=T_peak, T_onset20=T_on, T_onset10=T_on10, A_peak=A_peak, stations=np.array(m["station_order"]), dt=dt,
         note="patch index = (iy-1)*15+(ix-1) USGS order; times from origin at the patch (ramp over one interval); 1 Hz kernels, 2 s envelope smoothing")
print("wrote kernel_traveltimes.npz")
