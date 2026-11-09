"""Compare v1 and v2 kernels (and synthetics vs data) at the 0.4 Hz ringing sites F015, F049, F048.
Usage: python ringing_sites_v1_v2.py  (run from inversion/; writes diagnostics/ringing_sites_v1_v2.png/.json)"""
import json, os, sys
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITES = ["F015", "F049", "F048"]; CTRL = ["E053", "F025"]   # ringing sites + two well-behaved near sites for reference
man = json.load(open(f"{INV}/kernel_manifest.json")); order = man["station_order"]; npts = man["n_points"]; dt = man["dt_s"]; fs = 1/dt
G1 = np.load(f"{INV}/green_functions_matrix_1hz.npy", mmap_mode="r"); G2 = np.load(f"{INV}/kernels_v2/usgs/green_functions_matrix_1hz.npy", mmap_mode="r")
model = np.loadtxt(f"{INV}/runs_v2/run10_v2usgs_lp025/run10_model.txt", comments="#")   # lat lon depth slip_cm rake strike dip t_rup t1 t2
obs_all = np.loadtxt(f"{INV}/runs/run05_aligned_lp025/observed/obs_velocity_raw.txt").reshape(len(order), 3, npts)
dist = np.loadtxt(f"{INV}/subfault_distances.txt")
def stf(T1, T2, n):
    """two-lobe cosine slip-rate (unit area), same form as create_sinusoidal_stf"""
    n1, n2 = int(round(T1/dt)), int(round(T2/dt)); s = np.zeros(n)
    t1 = np.arange(n1)*dt; t2 = np.arange(n2)*dt
    s[:n1] = 0.5*(1-np.cos(np.pi*t1/max(T1,dt))); s[n1:n1+n2] = 0.5*(1+np.cos(np.pi*t2/max(T2,dt)))
    return s/(s.sum()*dt) if s.sum() > 0 else s
def synth(G, si):
    rows = slice(si*3*npts, (si+1)*3*npts); g = np.asarray(G[rows, :]).reshape(3, npts, -1)
    out = np.zeros((3, npts))
    for k in range(model.shape[0]):
        slip = model[k, 3]/100
        if slip <= 0: continue
        rk = np.radians(model[k, 4]); s = stf(model[k, 8], model[k, 9], npts); shift = int(round(model[k, 7]/dt))
        src = np.zeros(npts); src[shift:] = s[:npts-shift] * slip
        for c in range(3):
            out[c] += np.fft.irfft(np.fft.rfft(g[c, :, 2*k])*np.fft.rfft(src), npts)*np.cos(rk) + np.fft.irfft(np.fft.rfft(g[c, :, 2*k+1])*np.fft.rfft(src), npts)*np.sin(rk)
    return out * dt
sos = butter(4, [0.05, 1.0], btype="bandpass", fs=fs, output="sos")
res = {}; fig, axes = plt.subplots(len(SITES)+len(CTRL), 3, figsize=(15, 3.1*(len(SITES)+len(CTRL))))
for r, st in enumerate(SITES+CTRL):
    si = order.index(st); o = sosfiltfilt(sos, obs_all[si], axis=1); s1 = sosfiltfilt(sos, synth(G1, si), axis=1); s2 = sosfiltfilt(sos, synth(G2, si), axis=1)
    # kernel spectra: dip-slip column of patch 83 (hypocentre area) at this site, E component, raw
    k = 82; g1 = np.asarray(G1[si*3*npts:(si*3+1)*npts, 2*k+1]); g2 = np.asarray(G2[si*3*npts:(si*3+1)*npts, 2*k+1])
    f, P1 = welch(g1, fs=fs, nperseg=2048); _, P2 = welch(g2, fs=fs, nperseg=2048); m = (f > 0.05) & (f < 1.0)
    fpk1 = f[m][np.argmax(P1[m])]; fpk2 = f[m][np.argmax(P2[m])]
    rms = lambda a: float(np.sqrt(np.mean(a**2)))
    # synthetic spectra vs observed, E component, 0.05-1 Hz
    fo, Po = welch(o[0], fs=fs, nperseg=2048); _, Ps1 = welch(s1[0], fs=fs, nperseg=2048); _, Ps2 = welch(s2[0], fs=fs, nperseg=2048)
    band = lambda P, lo, hi: float(np.trapezoid(P[(fo>=lo)&(fo<hi)], fo[(fo>=lo)&(fo<hi)]))
    res[st] = {"kernel_peak_hz_v1": float(fpk1), "kernel_peak_hz_v2": float(fpk2), "kernel_rms_ratio_v2_v1": rms(g2)/rms(g1),
               "syn_rms_ratio_v2_v1_E": rms(s2[0])/rms(s1[0]), "obs_rms_E": rms(o[0]), "syn1_rms_E": rms(s1[0]), "syn2_rms_E": rms(s2[0]),
               "power_0.3-0.5Hz_over_0.05-0.3Hz": {"obs": band(Po,0.3,0.5)/band(Po,0.05,0.3), "v1": band(Ps1,0.3,0.5)/band(Ps1,0.05,0.3), "v2": band(Ps2,0.3,0.5)/band(Ps2,0.05,0.3)},
               "cc_E_v1": float(np.corrcoef(o[0], s1[0])[0,1]), "cc_E_v2": float(np.corrcoef(o[0], s2[0])[0,1])}
    t = np.arange(npts)*dt; ax = axes[r, 0]; ax.plot(t, o[0], "k", lw=0.8, label="obs"); ax.plot(t, s1[0], "b", lw=0.7, label="syn v1"); ax.plot(t, s2[0], "r", lw=0.7, label="syn v2"); ax.set_xlim(0, 90); ax.set_title(f"{st} E, 0.05-1 Hz, run10 model", fontsize=9); ax.legend(fontsize=7)
    ax = axes[r, 1]; ax.semilogy(fo, Po, "k", fo, Ps1, "b", fo, Ps2, "r"); ax.set_xlim(0.03, 1.2); ax.axvline(0.4, color="gray", ls=":"); ax.set_title("PSD obs (k) / syn v1 (b) / syn v2 (r)", fontsize=9)
    ax = axes[r, 2]; ax.semilogy(f, P1, "b", f, P2, "r"); ax.set_xlim(0.03, 1.2); ax.axvline(0.4, color="gray", ls=":"); ax.set_title(f"kernel PSD, patch 83 ds, E: v1 peak {fpk1:.2f} Hz, v2 peak {fpk2:.2f} Hz", fontsize=9)
for ax in axes[-1]: ax.set_xlabel("time [s] / frequency [Hz]")
fig.tight_layout(); fig.savefig(f"{INV}/diagnostics/ringing_sites_v1_v2.png", dpi=120)
json.dump(res, open(f"{INV}/diagnostics/ringing_sites_v1_v2.json", "w"), indent=1)
for st, v in res.items():
    print(f"{st}: kernel peak v1 {v['kernel_peak_hz_v1']:.2f} Hz -> v2 {v['kernel_peak_hz_v2']:.2f} Hz, kernel rms v2/v1 {v['kernel_rms_ratio_v2_v1']:.2f}; syn rms v2/v1 {v['syn_rms_ratio_v2_v1_E']:.2f}; "
          f"HF/LF power obs {v['power_0.3-0.5Hz_over_0.05-0.3Hz']['obs']:.2f} v1 {v['power_0.3-0.5Hz_over_0.05-0.3Hz']['v1']:.2f} v2 {v['power_0.3-0.5Hz_over_0.05-0.3Hz']['v2']:.2f}; cc E v1 {v['cc_E_v1']:.2f} v2 {v['cc_E_v2']:.2f}")
