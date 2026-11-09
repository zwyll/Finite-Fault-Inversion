"""Kernel-level v1 vs v2 comparison at the ringing sites: PSD averaged over the 40 strongest columns, band-power
ratio (0.3-0.5 Hz)/(0.05-0.3 Hz), coda ratio (energy 60-120 s / 0-60 s), spectral peak in 0.2-0.6 Hz, and
synthetics with all rise times = 4 s (removes the rise-time confound) vs data at 0.05-1 Hz and 0.3-0.6 Hz."""
import json, os
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITES = ["F015", "F049", "F048", "E053", "F025", "F045"]
man = json.load(open(f"{INV}/kernel_manifest.json")); order = man["station_order"]; npts = man["n_points"]; dt = man["dt_s"]; fs = 1/dt
G1 = np.load(f"{INV}/green_functions_matrix_1hz.npy", mmap_mode="r"); G2 = np.load(f"{INV}/kernels_v2/usgs/green_functions_matrix_1hz.npy", mmap_mode="r")
model = np.loadtxt(f"{INV}/runs_v2/run10_v2usgs_lp025/run10_model.txt", comments="#"); model[:, 8] = 2.0; model[:, 9] = 2.0
obs_all = np.loadtxt(f"{INV}/runs/run05_aligned_lp025/observed/obs_velocity_raw.txt").reshape(len(order), 3, npts)
def stf(T1, T2, n):
    n1, n2 = int(round(T1/dt)), int(round(T2/dt)); s = np.zeros(n); t1 = np.arange(n1)*dt; t2 = np.arange(n2)*dt
    s[:n1] = 0.5*(1-np.cos(np.pi*t1/T1)); s[n1:n1+n2] = 0.5*(1+np.cos(np.pi*t2/T2)); return s/(s.sum()*dt)
def synth(g):
    out = np.zeros((3, npts)); s = stf(2.0, 2.0, npts)
    for k in range(model.shape[0]):
        slip = model[k, 3]/100
        if slip <= 0: continue
        rk = np.radians(model[k, 4]); shift = int(round(model[k, 7]/dt)); src = np.zeros(npts); src[shift:] = s[:npts-shift]*slip; S = np.fft.rfft(src)
        for c in range(3):
            out[c] += np.fft.irfft(np.fft.rfft(g[c, :, 2*k])*S, npts)*np.cos(rk) + np.fft.irfft(np.fft.rfft(g[c, :, 2*k+1])*S, npts)*np.sin(rk)
    return out
def bp(lo, hi): return butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
t = np.arange(npts)*dt; i30 = int(30/dt); i60 = int(60/dt)
res = {}; fig, axes = plt.subplots(len(SITES), 3, figsize=(15, 2.9*len(SITES)))
for r, st in enumerate(SITES):
    si = order.index(st); g1 = np.asarray(G1[si*3*npts:(si+1)*3*npts, :]).reshape(3, npts, -1); g2 = np.asarray(G2[si*3*npts:(si+1)*3*npts, :]).reshape(3, npts, -1)
    amp = np.abs(g1).max(axis=(0, 1)); cols = np.argsort(-amp)[:40]
    def psd_avg(g):
        P = 0
        for c in cols:
            for comp in range(3):
                f, Pc = welch(g[comp, :, c], fs=fs, nperseg=2048); P = P + Pc
        return f, P/(3*len(cols))
    f, P1 = psd_avg(g1); _, P2 = psd_avg(g2)
    def band(P, lo, hi): m = (f >= lo) & (f < hi); return float(np.trapezoid(P[m], f[m]))
    def coda(g): e = (g[:, :, cols]**2); return float(e[:, i30:i60, :].sum()/e[:, :i30, :].sum())
    mpk = (f > 0.2) & (f < 0.6)
    o = obs_all[si]; s1 = synth(g1); s2 = synth(g2)
    out = {"hf_lf_kernel_v1": band(P1, .3, .5)/band(P1, .05, .3), "hf_lf_kernel_v2": band(P2, .3, .5)/band(P2, .05, .3),
           "peak_0.2-0.6Hz_v1": float(f[mpk][np.argmax(P1[mpk])]), "peak_0.2-0.6Hz_v2": float(f[mpk][np.argmax(P2[mpk])]),
           "peak_prominence_v1": float(P1[mpk].max()/np.median(P1[mpk])), "peak_prominence_v2": float(P2[mpk].max()/np.median(P2[mpk])),
           "coda_ratio_v1": coda(g1), "coda_ratio_v2": coda(g2), "P1": P1, "P2": P2}
    for lo, hi, tag in [(0.05, 1.0, "wide"), (0.3, 0.6, "ring")]:
        sos = bp(lo, hi); of = sosfiltfilt(sos, o, axis=1); a1 = sosfiltfilt(sos, s1, axis=1); a2 = sosfiltfilt(sos, s2, axis=1)
        rms = lambda a: float(np.sqrt(np.mean(a**2)))
        out[f"amp_{tag}_v1"] = rms(a1)/rms(of); out[f"amp_{tag}_v2"] = rms(a2)/rms(of)
        out[f"cc_{tag}_v1"] = float(np.mean([np.corrcoef(of[c], a1[c])[0, 1] for c in range(3)])); out[f"cc_{tag}_v2"] = float(np.mean([np.corrcoef(of[c], a2[c])[0, 1] for c in range(3)]))
        if tag == "ring": oR, a1R, a2R = of, a1, a2
    res[st] = out
    ax = axes[r, 0]; ax.semilogy(f, P1, "b", label="v1"); ax.semilogy(f, P2, "r", label="v2"); ax.set_xlim(0.03, 1.2); ax.axvspan(0.3, 0.5, color="gray", alpha=0.15); ax.set_title(f"{st}: kernel PSD, 40 strongest columns", fontsize=9); ax.legend(fontsize=7)
    ax = axes[r, 1]; ax.plot(t, oR[0], "k", lw=0.7); ax.plot(t, a1R[0], "b", lw=0.6); ax.plot(t, a2R[0], "r", lw=0.6); ax.set_xlim(0, 120); ax.set_title(f"E, 0.3-0.6 Hz: obs (k), syn v1 (b), syn v2 (r), rise 4 s; amp v1 {out['amp_ring_v1']:.1f} v2 {out['amp_ring_v2']:.1f}", fontsize=8)
    ax = axes[r, 2]; e1 = np.cumsum((g1[:, :, cols]**2).sum(axis=(0, 2))); e2 = np.cumsum((g2[:, :, cols]**2).sum(axis=(0, 2))); ax.plot(t, e1/e1[-1], "b", t, e2/e2[-1], "r"); ax.set_title(f"cumulative kernel energy: coda(60-120)/(0-60) v1 {out['coda_ratio_v1']:.2f} v2 {out['coda_ratio_v2']:.2f}", fontsize=8); ax.set_xlim(0, 120)
ctrl = ["E053", "F025", "F045"]; ref1 = np.mean([res[c]["P1"] for c in ctrl], axis=0); ref2 = np.mean([res[c]["P2"] for c in ctrl], axis=0)
mb = (f >= 0.3) & (f <= 0.5)
for st in res:
    A1 = res[st].pop("P1")/ref1; A2 = res[st].pop("P2")/ref2
    res[st]["amp_spec_peak_v1"] = (float(f[mb][np.argmax(A1[mb])]), float(np.sqrt(A1[mb].max()))); res[st]["amp_spec_peak_v2"] = (float(f[mb][np.argmax(A2[mb])]), float(np.sqrt(A2[mb].max())))
    res[st]["amp_spec_mean_0.3-0.5_v1"] = float(np.sqrt(A1[mb].mean())); res[st]["amp_spec_mean_0.3-0.5_v2"] = float(np.sqrt(A2[mb].mean()))
for ax in axes[-1]: ax.set_xlabel("frequency [Hz] / time [s]")
fig.tight_layout(); fig.savefig(f"{INV}/diagnostics/ringing_kernels_v1_v2.png", dpi=120); json.dump(res, open(f"{INV}/diagnostics/ringing_kernels_v1_v2.json", "w"), indent=1)
print("site  HF/LF kernel v1 v2 | site amplification vs controls | coda | synthetics (rise 4 s, run10 slip) vs data")
for st, o in res.items():
    print(f"{st:5s} {o['hf_lf_kernel_v1']:8.2f} {o['hf_lf_kernel_v2']:6.2f} | site amp 0.3-0.5 Hz (peak f, x): v1 {o['amp_spec_peak_v1'][0]:.2f} Hz x{o['amp_spec_peak_v1'][1]:.1f} (mean x{o['amp_spec_mean_0.3-0.5_v1']:.1f}), v2 {o['amp_spec_peak_v2'][0]:.2f} Hz x{o['amp_spec_peak_v2'][1]:.1f} (mean x{o['amp_spec_mean_0.3-0.5_v2']:.1f}) | coda30-60/0-30 {o['coda_ratio_v1']:.3f}/{o['coda_ratio_v2']:.3f} | amp wide {o['amp_wide_v1']:.2f}/{o['amp_wide_v2']:.2f} cc {o['cc_wide_v1']:.2f}/{o['cc_wide_v2']:.2f} | amp .3-.6 {o['amp_ring_v1']:.2f}/{o['amp_ring_v2']:.2f} cc {o['cc_ring_v1']:.2f}/{o['cc_ring_v2']:.2f}")
