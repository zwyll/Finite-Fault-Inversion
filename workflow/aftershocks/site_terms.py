#!/usr/bin/env python
"""
Station- and component-wise site terms from the Hercules point-source aftershock runs.
For each event e, station i, component c (E, N, Up) and frequency band b: r = FAS_obs / FAS_syn (0-100 s window).
Source level is removed per event and band by dividing by the network median of the HORIZONTAL ratio, so the term is
    T[i, c, b] = geometric mean over events of  r[e,i,c,b] / median_i( sqrt(r[e,i,E,b] r[e,i,N,b]) ).
Relative to the network: horizontals average to 1 by construction; the vertical term carries the model's Z/H error.
Also written: the anchored variant A[i, c, b] = r averaged over events WITHOUT normalisation (absolute obs/syn, includes the
unknown source level, listed for reference), and the event-to-event scatter of T (log-std) as a consistency measure.
Output site_terms_0422.npz (+ .json summary, figure).
"""
import csv, json, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
events = ["20240422182652", "20240422183248", "20240423000405", "20240422141124"]
bands = [(0.25, 0.5), (0.5, 1.0), (1.0, 2.0)]; blab = [f"{a:g}-{b:g}" for a, b in bands]
st = {r["name"]: r for r in csv.DictReader(open(os.path.join(HERE, "..", "..", "hercules_gf", "build_v2", "stations.csv")))}
R = []; names = None; used_all = None
for ev in events:
    S = np.load(os.path.join(HERE, f"syn_{ev}_hercules2hz.npz")); v = S["v"].astype(float); dt = float(S["dt"]); names = [str(s) for s in S["stations"]]
    o = np.loadtxt(os.path.join(HERE, "obs", ev, "obs_velocity_raw.txt")).reshape(len(names), 3, -1)
    n = int(100 / dt); f = np.fft.rfftfreq(n, dt)
    So = np.abs(np.fft.rfft(o[:, :, :n], axis=-1)); Ss = np.abs(np.fft.rfft(v[:, :, :n], axis=-1))
    r = np.full((len(names), 3, len(bands)), np.nan)
    used = np.array([np.any(o[i]) for i in range(len(names))])
    for ib, (a, b) in enumerate(bands):
        m = (f >= a) & (f <= b)
        r[:, :, ib] = np.exp(np.mean(np.log(np.maximum(So[..., m], 1e-30)) - np.log(np.maximum(Ss[..., m], 1e-30)), axis=-1))
    r[~used] = np.nan
    R.append(r); used_all = used if used_all is None else (used_all & used)
R = np.array(R)                                             # (events, sta, comp, band)   obs / syn
H = np.sqrt(R[:, :, 0, :] * R[:, :, 1, :])                  # (events, sta, band) horizontal geometric mean
norm = np.nanmedian(H, axis=1)                              # (events, band) network median horizontal obs/syn = source-level proxy
T_e = R / norm[:, None, None, :]
T = np.exp(np.nanmean(np.log(T_e), axis=0)); T_std = np.nanstd(np.log(T_e), axis=0)
A = np.exp(np.nanmean(np.log(R), axis=0))
ZH_T = T[:, 2, :] / np.sqrt(T[:, 0, :] * T[:, 1, :])      # obs/syn Z/H term per station (>1: synthetic Z too strong vs H ... careful: obs/syn)
np.savez(os.path.join(HERE, "site_terms_0422.npz"), T=T, T_logstd=T_std, A=A, R=R, norm=norm, stations=np.array(names), used=used_all, bands=np.array(bands), events=np.array(events))
summ = {"events": events, "bands": blab, "source_level_norm_H_obs_over_syn": {ev: [float(x) for x in norm[k]] for k, ev in enumerate(events)},
        "median_T_vertical": [float(np.nanmedian(T[:, 2, ib])) for ib in range(len(bands))],
        "median_event_scatter_logstd_H": [float(np.nanmedian(T_std[:, :2, ib])) for ib in range(len(bands))],
        "median_event_scatter_logstd_Z": [float(np.nanmedian(T_std[:, 2, ib])) for ib in range(len(bands))],
        "station_logstd_of_T_H": [float(np.nanstd(np.log(np.sqrt(T[:, 0, ib] * T[:, 1, ib])))) for ib in range(len(bands))]}
json.dump(summ, open(os.path.join(HERE, "site_terms_0422.json"), "w"), indent=1)
print("source-level proxy (network median horizontal obs/syn) per event and band:")
for k, ev in enumerate(events): print(f"  {ev}: " + "  ".join(f"{blab[ib]} {norm[k, ib]:.2f}" for ib in range(len(bands))))
print("median vertical term T_Z (obs/syn relative to horizontals):", " ".join(f"{x:.2f}" for x in summ["median_T_vertical"]))
print("event-to-event scatter of the station term (median log-std) H:", " ".join(f"{x:.2f}" for x in summ["median_event_scatter_logstd_H"]), " Z:", " ".join(f"{x:.2f}" for x in summ["median_event_scatter_logstd_Z"]))
print("station-to-station spread of the horizontal term (log-std):", " ".join(f"{x:.2f}" for x in summ["station_logstd_of_T_H"]))
# figure: horizontal and vertical terms vs distance from the mainshock hypocentre, with event scatter
hyp = (23.819, 121.562); dist = np.array([np.hypot((float(st[s]["lat"]) - hyp[0]) * 111.2, (float(st[s]["lon"]) - hyp[1]) * 111.2 * np.cos(np.radians(hyp[0]))) for s in names])
fig, axes = plt.subplots(2, len(bands), figsize=(5 * len(bands), 7), sharey=True)
for ib in range(len(bands)):
    TH = np.sqrt(T[:, 0, ib] * T[:, 1, ib])
    axes[0, ib].errorbar(dist, TH, yerr=[TH - TH * np.exp(-np.nanmedian(T_std[:, :2, ib], axis=1)), TH * np.exp(np.nanmedian(T_std[:, :2, ib], axis=1)) - TH], fmt="o", ms=4, lw=0.6, c="C0")
    axes[1, ib].errorbar(dist, T[:, 2, ib], yerr=[T[:, 2, ib] - T[:, 2, ib] * np.exp(-T_std[:, 2, ib]), T[:, 2, ib] * np.exp(T_std[:, 2, ib]) - T[:, 2, ib]], fmt="o", ms=4, lw=0.6, c="C3")
    for ax, lab in ((axes[0, ib], "horizontal term (geomean E,N)"), (axes[1, ib], "vertical term")):
        ax.set_yscale("log"); ax.axhline(1, color="k", lw=0.6); ax.set_title(f"{blab[ib]} Hz: {lab}", fontsize=9); ax.grid(alpha=0.3, which="both"); ax.set_ylim(0.2, 5)
    axes[1, ib].set_xlabel("distance from mainshock hypocentre [km]")
axes[0, 0].set_ylabel("obs / syn, relative to network-median horizontal"); axes[1, 0].set_ylabel("obs / syn, relative to network-median horizontal")
fig.suptitle("Station site terms from 4 aftershock point-source runs (error bars: event-to-event scatter)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "site_terms_0422.png"), dpi=120); print("wrote site_terms_0422.{npz,json,png}")
