#!/usr/bin/env python
"""How the run 16 smeared patch function (green) is built from the point-patch function (blue) with a boxcar.
Numbers of the peak-slip patch of run 16 d_smear7: slip 2.07 m, T1 = T2 = 1.44 s, t_rup 15.6 s, v_rup 2.3 km/s -> T = 7/2.3 = 3.1 s."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
dt = 0.005; n = 2 ** 13; t = np.arange(n) * dt
D, T1, T2, t0, v, P = 2.07, 1.44, 1.44, 15.6, 2.3, 7.0
T = P / v

def sinus(T1, T2, D, t0):
    s = np.zeros(n); tl = t - t0; m1 = (tl >= 0) & (tl < T1); m2 = (tl >= T1) & (tl < T1 + T2)
    s[m1] = 1 - np.cos(np.pi * tl[m1] / T1); s[m2] = 1 + np.cos(np.pi * (T1 - tl[m2]) / T2)
    return s / np.trapezoid(s, dx=dt) * D

blue = sinus(T1, T2, D, t0)
nb = int(round(T / dt)); box = np.ones(nb) / nb                       # unit-area boxcar, duration T
green_t = np.convolve(blue, box, mode="same")                        # time domain: running mean over T, centred
f = np.fft.rfftfreq(n, dt)
green_f = np.fft.irfft(np.fft.rfft(blue) * np.sinc(f * T), n)        # frequency domain: what the code does (zero-phase)
causal = np.roll(green_t, nb // 2)                                   # boxcar starting at the onset instead of centred
cen = lambda s: float(np.sum(t * s) / np.sum(s))

fig, axes = plt.subplots(2, 3, figsize=(19, 9.5))
xl = (t0 - 4, t0 + 7)
# (a) blue
ax = axes[0, 0]; ax.plot(t, blue, "C0", lw=2); ax.axvline(t0, color="k", lw=0.8, ls=":")
ax.axvline(cen(blue), color="C0", lw=1, ls="--"); ax.text(cen(blue) + 0.1, 0.9 * blue.max(), f"centroid {cen(blue):.2f} s", color="C0", fontsize=8)
ax.set_xlim(*xl); ax.set_xlabel("time after origin [s]"); ax.set_ylabel("patch slip rate [m/s]")
ax.set_title(f"(a) BLUE: point-patch function\nsinusoid T1 = T2 = {T1:.2f} s, slip {D:.2f} m, onset t_rup = {t0} s", fontsize=10)
# (b) boxcar
ax = axes[0, 1]; tb = np.arange(-6, 6, dt); b = np.where(np.abs(tb) <= T / 2, 1 / T, 0.0)
ax.plot(tb, b, "C2", lw=2); ax.fill_between(tb, 0, b, color="C2", alpha=0.2)
ax.annotate("", xy=(T / 2, 1.15 / T), xytext=(-T / 2, 1.15 / T), arrowprops=dict(arrowstyle="<->", color="k"))
ax.text(0, 1.2 / T, f"T = patch width / v_rup = {P:.0f} km / {v} km/s = {T:.1f} s", ha="center", fontsize=9)
ax.text(0, 0.5 / T, f"height 1/T = {1 / T:.2f} /s\narea = 1", ha="center", fontsize=9)
ax.set_xlim(-6, 6); ax.set_ylim(0, 1.5 / T); ax.set_xlabel("time relative to the patch onset [s]"); ax.set_ylabel("weight [1/s]")
ax.set_title("(b) the boxcar: constant over T, zero elsewhere, CENTRED on 0\n(the rupture front releases the patch's moment at a constant rate while crossing it)", fontsize=10)
# (c) convolution in the time domain
ax = axes[0, 2]; ax.plot(t, blue, "C0", lw=1.5, label="blue")
ax.plot(t, green_t, "C2", lw=2.5, label="green = running mean of blue over a window of length T")
for tc, col in ((t0 - 0.4, "0.3"), (t0 + 1.45, "0.5"), (t0 + 3.3, "0.7")):
    w = (t >= tc - T / 2) & (t <= tc + T / 2)
    ax.fill_between(t[w], 0, blue[w], color=col, alpha=0.25)
    val = blue[w].mean(); ax.plot([tc], [val], "o", color="C2", ms=7, mec="k")
    ax.annotate("", xy=(tc, val), xytext=(tc, 0), arrowprops=dict(arrowstyle="-", color=col, lw=1, ls="--"))
    ax.text(tc, -0.09, f"window at {tc - t0:+.1f} s", ha="center", fontsize=7, color=col)
ax.set_xlim(*xl); ax.set_ylim(-0.15, 1.55); ax.set_xlabel("time after origin [s]"); ax.set_ylabel("patch slip rate [m/s]"); ax.legend(fontsize=8)
ax.set_title("(c) convolution = slide the window along, average blue inside it:\neach shaded window's mean is one point of green", fontsize=10)
# (d) spectra
ax = axes[1, 0]
B = np.abs(np.fft.rfft(blue)) * dt; G = np.abs(np.fft.rfft(green_f)) * dt
ax.plot(f, B / B[0], "C0", lw=2, label="|blue(f)|")
ax.plot(f, np.abs(np.sinc(f * T)), "C2--", lw=1.5, label=f"|sinc(f T)| = |sin(pi f T) / (pi f T)|, T = {T:.1f} s")
ax.plot(f, G / G[0], "C2", lw=2.5, label="|green(f)| = |blue(f)| x |sinc(f T)|")
ax.axvspan(0.05, 0.25, color="gold", alpha=0.3); ax.text(0.1, 0.05, "inversion band", fontsize=8)
for fx in (0.1, 0.25):
    ax.plot([fx], [abs(np.sinc(fx * T))], "ko", ms=4); ax.text(fx * 1.05, abs(np.sinc(fx * T)) + 0.03, f"{abs(np.sinc(fx * T)):.2f}", fontsize=8)
ax.axvline(1 / T, color="gray", lw=0.8); ax.text(1 / T * 1.03, 0.6, f"first zero 1/T = {1 / T:.2f} Hz", fontsize=8)
ax.set_xscale("log"); ax.set_xlim(0.02, 2); ax.set_ylim(0, 1.05); ax.set_xlabel("frequency [Hz]"); ax.set_ylabel("|spectrum| / value at f = 0"); ax.legend(fontsize=8, loc="upper right")
ax.set_title("(d) same thing in the frequency domain: convolution = multiplication;\nthe code multiplies each patch's STF spectrum by sinc(f T)", fontsize=10)
# (e) code path check
ax = axes[1, 1]
ax.plot(t, green_t, "C2", lw=4, alpha=0.4, label="green from the time-domain running mean (c)")
ax.plot(t, green_f, "k", lw=1, ls="--", label="green from rfft(blue) x sinc(f T) -> irfft  (what sa_inversion does)")
ax.plot(t, blue, "C0", lw=1, alpha=0.6, label="blue")
ax.set_xlim(*xl); ax.set_xlabel("time after origin [s]"); ax.set_ylabel("patch slip rate [m/s]"); ax.legend(fontsize=8)
ax.text(0.02, 0.6, f"max |difference| = {np.abs(green_t - green_f).max():.1e} m/s\n\nsame area (moment): blue {np.trapezoid(blue, dx=dt):.3f} m,\ngreen {np.trapezoid(green_f, dx=dt):.3f} m\n\nsame centroid: blue {cen(blue):.2f} s, green {cen(green_f):.2f} s\n\npeak lowered {blue.max():.2f} -> {green_f.max():.2f} m/s,\nduration widened {T1 + T2:.1f} -> ~{T1 + T2 + T:.1f} s",
        transform=ax.transAxes, fontsize=8.5, va="center", family="monospace")
ax.set_title("(e) both routes give the same green: PATCH_SMEAR_KM = 7 -> T = 7000 m / v_rup per patch,\nstf_freq * sinc(f T) in all three forward paths", fontsize=10)
# (f) centred vs causal
ax = axes[1, 2]
ax.plot(t, blue, "C0", lw=1.5, label="blue")
ax.plot(t, green_f, "C2", lw=2.5, label="centred boxcar (used): centroid unchanged")
ax.plot(t, causal, "C3", lw=1.5, ls="--", label="boxcar starting at the onset (tested, rejected): centroid + T/2")
for s_, c in ((blue, "C0"), (green_f, "C2"), (causal, "C3")):
    ax.axvline(cen(s_), color=c, lw=1, ls=":")
ax.annotate("", xy=(cen(causal), 1.3), xytext=(cen(blue), 1.3), arrowprops=dict(arrowstyle="->", color="C3"))
ax.text(0.5 * (cen(blue) + cen(causal)), 1.35, f"+{T / 2:.1f} s", color="C3", ha="center", fontsize=9)
ax.set_xlim(*xl); ax.set_ylim(0, 1.55); ax.set_xlabel("time after origin [s]"); ax.set_ylabel("patch slip rate [m/s]"); ax.legend(fontsize=8, loc="upper right")
ax.set_title("(f) why centred: same amplitude spectrum either way, but the causal version shifts\nevery patch 1.5 s late -> fine-vs-coarse cc 0.37 instead of 0.95", fontsize=10)
fig.suptitle("Green from blue: the within-patch smear of run 16 on the peak-slip patch (ix 10, iy 5)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.96)); out = os.path.join(HERE, "boxcar_explainer.png"); fig.savefig(out, dpi=110); print("wrote", out)
