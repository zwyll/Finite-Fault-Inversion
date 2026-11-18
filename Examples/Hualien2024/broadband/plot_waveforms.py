#!/usr/bin/env python
"""
Waveform comparisons for the best model (run 16 d_smear7 + Hercules bb_r16_rs07):
  (1) waveforms_<tag>_lf.png   : 0.05-0.25 Hz, selected stations, data vs inversion synthetic (7 km kernels) vs Hercules 1 Hz run
  (2) waveforms_<tag>_bb.png   : 0.05-1 Hz,    same stations,     data vs Hercules
  (3) waveforms_<tag>_all.png  : 0.05-0.25 Hz, all 74 stations, three components, data vs inversion vs Hercules
Usage: python plot_waveforms.py --run ../runs_v2/run16_smear/d_smear7 --fc-tag d_smear7 --bb compare_bb_r16_rs07_traces.npz --tag r16_rs07
"""
import argparse, csv, os
import numpy as np
from scipy.signal import butter, sosfiltfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
HYP = (23.819, 121.562)


def bp(x, dt, lo, hi):
    return sosfiltfilt(butter(4, [lo, hi], btype="bandpass", fs=1 / dt, output="sos"), x, axis=-1)


def cc_amp(o, s):
    cc = float(np.sum(o * s) / (np.sqrt(np.sum(o * o) * np.sum(s * s)) + 1e-30))
    amp = float(np.sqrt(np.mean(s * s) / max(np.mean(o * o), 1e-30)))
    return cc, amp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--fc-tag", required=True)
    ap.add_argument("--bb", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--n-sel", type=int, default=12); ap.add_argument("--tmax", type=float, default=100.0)
    ap.add_argument("--stations-csv", default=os.path.join(HERE, "..", "..", "hercules_gf", "build_v2", "stations.csv"))
    a = ap.parse_args()
    fc = np.load(os.path.join(a.run, f"forward_check_{a.fc_tag}_traces.npz"))
    obs_lf, syn_lf, sta, dt = fc["obs"], fc["syn"], [str(s) for s in fc["stations"]], float(fc["dt"])
    bb = np.load(a.bb, allow_pickle=True)
    bb_sta = [str(s) for s in bb["stations"]]
    idx = [bb_sta.index(s) for s in sta]
    herc_raw, obs_raw = bb["v_hercules"][idx].astype(float), bb["obs"][idx].astype(float)
    st = {r["name"]: r for r in csv.DictReader(open(a.stations_csv))}
    dist = np.array([np.hypot((float(st[s]["lat"]) - HYP[0]) * 111.2, (float(st[s]["lon"]) - HYP[1]) * 111.2 * np.cos(np.radians(HYP[0]))) for s in sta])
    order = np.argsort(dist)
    n_t = obs_lf.shape[-1]; t = np.arange(n_t) * dt; it = t <= a.tmax
    herc_lf = bp(herc_raw, dt, 0.05, 0.25); obs_bb = bp(obs_raw, dt, 0.05, 1.0); herc_bb = bp(herc_raw, dt, 0.05, 1.0)
    sel = order[np.linspace(0, len(order) - 1, a.n_sel).round().astype(int)]
    comps = "ENZ"

    def panel(axes, rows, data, syns, labels, colors, band):
        for r, i in enumerate(rows):
            nrm = np.abs(data[i][:, it]).max() + 1e-30
            for c in range(3):
                ax = axes[r, c]
                ax.plot(t[it], data[i, c, it] / nrm, "k", lw=0.7, label="data")
                txt = []
                for s_, lab, col in zip(syns, labels, colors):
                    ax.plot(t[it], s_[i, c, it] / nrm, col, lw=0.7, label=lab)
                    cc, amp = cc_amp(data[i, c, it], s_[i, c, it])
                    txt.append(f"{lab[:3]} cc {cc:.2f} A {amp:.2f}")
                ax.text(0.995, 0.95, "\n".join(txt), transform=ax.transAxes, ha="right", va="top", fontsize=5.5)
                ax.set_ylim(-1.1, 1.1); ax.set_yticks([]); ax.set_xlim(0, a.tmax)
                if c == 0:
                    ax.set_ylabel(f"{sta[i]}\n{dist[i]:.0f} km", fontsize=7)
                if r == 0:
                    ax.set_title(f"{comps[c]}  ({band})", fontsize=9)
                if r == len(rows) - 1:
                    ax.set_xlabel("time [s]", fontsize=8)
        axes[0, 0].legend(fontsize=6, loc="upper left")

    # (1) low band, selected stations
    fig, axes = plt.subplots(len(sel), 3, figsize=(15, 1.5 * len(sel)), sharex=True)
    panel(axes, sel, obs_lf, [syn_lf, herc_lf], ["inversion (7 km kernels)", "Hercules 1 Hz run"], ["C0", "C3"], "0.05-0.25 Hz")
    fig.suptitle(f"{a.tag}: data vs inversion synthetic vs Hercules broadband run, 0.05-0.25 Hz (traces per station normalised to data max)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(os.path.join(HERE, f"waveforms_{a.tag}_lf.png"), dpi=120); plt.close(fig)
    # (2) broadband, selected stations
    fig, axes = plt.subplots(len(sel), 3, figsize=(15, 1.5 * len(sel)), sharex=True)
    panel(axes, sel, obs_bb, [herc_bb], ["Hercules 1 Hz run"], ["C3"], "0.05-1 Hz")
    fig.suptitle(f"{a.tag}: data vs Hercules broadband run, 0.05-1 Hz (traces per station normalised to data max)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(os.path.join(HERE, f"waveforms_{a.tag}_bb.png"), dpi=120); plt.close(fig)
    # (3) all stations, low band, two blocks side by side
    half = (len(order) + 1) // 2
    blocks = [order[:half], order[half:]]
    fig, axes = plt.subplots(half, 6, figsize=(24, 0.85 * half))
    for b, rows in enumerate(blocks):
        sub = axes[:, 3 * b:3 * b + 3]
        for r, i in enumerate(rows):
            nrm = np.abs(obs_lf[i][:, it]).max() + 1e-30
            for c in range(3):
                ax = sub[r, c]
                ax.plot(t[it], obs_lf[i, c, it] / nrm, "k", lw=0.5)
                ax.plot(t[it], syn_lf[i, c, it] / nrm, "C0", lw=0.5)
                ax.plot(t[it], herc_lf[i, c, it] / nrm, "C3", lw=0.5, alpha=0.8)
                ax.set_ylim(-1.1, 1.1); ax.set_xlim(0, a.tmax); ax.set_yticks([]); ax.set_xticks([])
                if c == 0:
                    ax.set_ylabel(f"{sta[i]} {dist[i]:.0f}", fontsize=6, rotation=0, ha="right", va="center")
                if r == 0:
                    ax.set_title(comps[c], fontsize=8)
        for r in range(len(rows), half):
            for c in range(3):
                sub[r, c].axis("off")
    fig.suptitle(f"{a.tag}: all {len(order)} stations, 0.05-0.25 Hz, 0-{a.tmax:.0f} s; black data, blue inversion synthetic, red Hercules run (sorted by hypocentral distance, km)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.99)); fig.savefig(os.path.join(HERE, f"waveforms_{a.tag}_all.png"), dpi=100); plt.close(fig)
    # summary numbers
    for name, s_ in (("inversion", syn_lf), ("hercules_lf", herc_lf)):
        cc = [cc_amp(obs_lf[i][:, it], s_[i][:, it])[0] for i in range(len(sta))]
        amp = [cc_amp(obs_lf[i][:, it], s_[i][:, it])[1] for i in range(len(sta))]
        print(f"{name:12s} 0.05-0.25 Hz: median station cc {np.median(cc):.3f}, median amp ratio {np.exp(np.median(np.log(amp))):.3f}")
    cc = [cc_amp(obs_bb[i][:, it], herc_bb[i][:, it])[0] for i in range(len(sta))]
    amp = [cc_amp(obs_bb[i][:, it], herc_bb[i][:, it])[1] for i in range(len(sta))]
    print(f"hercules_bb  0.05-1 Hz:    median station cc {np.median(cc):.3f}, median amp ratio {np.exp(np.median(np.log(amp))):.3f}")
    print("wrote", [f"waveforms_{a.tag}_{k}.png" for k in ("lf", "bb", "all")])


if __name__ == "__main__":
    main()
