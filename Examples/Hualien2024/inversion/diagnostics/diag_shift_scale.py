#!/usr/bin/env python
"""Waveform-term diagnostics on saved forward-check trace archives (obs/syn already band-passed).

For each archive: per-station contribution to the code misfit (0.5 L1 + 0.5 L2 per RMS-normalised
trace + 0.1 (1-cc)), grouped by epicentral distance; global time-shift scan of the synthetics;
per-station optimal shift; optimal amplitude scale; misfit variants (L2-only, L1-only, envelope).
Usage: diag_shift_scale.py tag=path.npz [tag=path.npz ...]
"""
import csv, sys, os, json
import numpy as np
from scipy.signal import hilbert

INV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
qc = {r['station']: r for r in csv.DictReader(open(os.path.join(INV, 'observed/processing_qc.csv')))}
HYP = (23.819, 121.562)


def dist_km(st):
    r = qc[st]
    return float(np.hypot((float(r['lat']) - HYP[0]) * 111.0, (float(r['lon']) - HYP[1]) * 111.0 * np.cos(np.radians(HYP[0]))))


def station_rms(D):
    # code: max over components of per-component RMS, applied to all 3 components
    return np.sqrt(np.mean(D ** 2, axis=2)).max(axis=1)  # (n_sta,)


def code_misfit_per_station(D, S, l1w=0.5, l2w=0.5, cw=0.1, mode='code'):
    """Return (n_sta,) misfit contributions. mode: code | l2 | l1 | env (envelope L2) | corr."""
    rms = station_rms(D)[:, None, None]
    o, s = D / rms, S / rms
    diff = o - s
    l1 = np.mean(np.abs(diff), axis=2)
    l2 = np.mean(diff ** 2, axis=2)
    o_c = o - o.mean(axis=2, keepdims=True)
    s_c = s - s.mean(axis=2, keepdims=True)
    so, ss = o_c.std(axis=2), s_c.std(axis=2)
    cc = np.where((so > 1e-8) & (ss > 1e-8), np.mean(o_c * s_c, axis=2) / (so * ss + 1e-300), 0.0)
    corr_term = 1.0 - cc
    if mode == 'code':
        per = l1w * l1 + l2w * l2 + cw * corr_term
    elif mode == 'l2':
        per = l2 + cw * corr_term
    elif mode == 'l1':
        per = l1 + cw * corr_term
    elif mode == 'env':
        eo, es = np.abs(hilbert(o, axis=2)), np.abs(hilbert(s, axis=2))
        per = np.mean((eo - es) ** 2, axis=2) + cw * corr_term
    elif mode == 'corr':
        per = corr_term
    return per.sum(axis=1), cc


def vr(D, S):
    return 1.0 - np.sum((D - S) ** 2) / np.sum(D ** 2)


def shift(S, n):
    out = np.zeros_like(S)
    if n > 0:
        out[..., n:] = S[..., :-n]
    elif n < 0:
        out[..., :n] = S[..., -n:]
    else:
        out[...] = S
    return out


def main():
    bins = [(0, 25), (25, 60), (60, 100), (100, 200)]
    report = {}
    for arg in sys.argv[1:]:
        tag, path = arg.split('=', 1)
        z = np.load(path)
        D, S, sta, dt = z['obs'].astype(float), z['syn'].astype(float), list(z['stations']), float(z['dt'])
        d = np.array([dist_km(s) for s in sta])
        n = len(sta)
        Z = np.zeros_like(S)
        print(f"\n===== {tag}: {path}  ({n} stations, dt {dt})")
        res = {}
        for mode in ['code', 'l2', 'l1', 'env']:
            m_model, cc = code_misfit_per_station(D, S, mode=mode)
            m_zero, _ = code_misfit_per_station(D, Z, mode=mode)
            res[mode] = (m_model.sum(), m_zero.sum())
            print(f"  misfit[{mode:4s}]  model {m_model.sum():8.2f}   zero {m_zero.sum():8.2f}   ratio {m_model.sum() / m_zero.sum():.3f}")
        m_model, cc = code_misfit_per_station(D, S, mode='code')
        m_zero, _ = code_misfit_per_station(D, Z, mode='code')
        print("  by distance bin: n  misfit_model  misfit_zero  mean(cc)  VR_bin  amp_bin")
        for lo, hi in bins:
            k = (d >= lo) & (d < hi)
            if k.sum() == 0:
                continue
            print(f"    {lo:3d}-{hi:3d} km {k.sum():3d}  {m_model[k].sum():8.2f}  {m_zero[k].sum():8.2f}  {cc[k].mean():6.3f}  "
                  f"{vr(D[k], S[k]):6.3f}  {np.sqrt(np.sum(S[k]**2)/np.sum(D[k]**2)):5.2f}")
        # energy share of the data by bin (what an un-normalised L2 would weight)
        e = np.sum(D ** 2, axis=(1, 2))
        print("  data energy share by bin:", " ".join(f"{lo}-{hi}:{e[(d>=lo)&(d<hi)].sum()/e.sum():.2f}" for lo, hi in bins))
        # global shift scan
        print("  global shift scan (s: VR, code misfit, median cc):")
        best = None
        scan = []
        for sh in np.arange(-2.0, 5.01, 0.5):
            Ssh = shift(S, int(round(sh / dt)))
            mm, ccs = code_misfit_per_station(D, Ssh)
            v = vr(D, Ssh)
            scan.append((sh, v, mm.sum(), float(np.median(ccs))))
            if best is None or mm.sum() < best[2]:
                best = (sh, v, mm.sum(), float(np.median(ccs)))
        print("   " + "  ".join(f"{sh:+.1f}:{v:.2f}/{mm:.0f}/{c:.2f}" for sh, v, mm, c in scan))
        print(f"   best global shift {best[0]:+.1f} s: VR {best[1]:.3f}, misfit {best[2]:.1f} (zero {m_zero.sum():.1f})")
        # per-station optimal shift (|shift| <= 5 s), applied to all 3 comps of that station
        Sopt = np.zeros_like(S)
        shifts = np.zeros(n)
        for i in range(n):
            bi, bm = 0, np.inf
            for ns in range(int(-5 / dt), int(5 / dt) + 1, 5):
                Ssh = shift(S[i:i + 1], ns)
                mm, _ = code_misfit_per_station(D[i:i + 1], Ssh)
                if mm[0] < bm:
                    bm, bi = mm[0], ns
            shifts[i] = bi * dt
            Sopt[i] = shift(S[i:i + 1], bi)[0]
        mm_opt, cc_opt = code_misfit_per_station(D, Sopt)
        print(f"  per-station optimal shift: misfit {mm_opt.sum():.1f}, VR {vr(D, Sopt):.3f}, median cc {np.median(cc_opt):.2f}, "
              f"median shift {np.median(shifts):+.2f} s, IQR {np.percentile(shifts,25):+.2f}..{np.percentile(shifts,75):+.2f}")
        # optimal amplitude scale (global), with and without shift
        for lab, SS in [('as is', S), ('per-sta shift', Sopt)]:
            a = np.sum(D * SS) / np.sum(SS ** 2)
            mm_a, _ = code_misfit_per_station(D, a * SS)
            print(f"  optimal global scale ({lab}): a = {a:.2f}, VR {vr(D, a*SS):.3f}, misfit {mm_a.sum():.1f}")
        # scale scan at fixed synthetics: does the code misfit prefer a < 1?
        scales = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
        print("  scale scan (code misfit):", " ".join(f"{a}:{code_misfit_per_station(D, a*S)[0].sum():.1f}" for a in scales))
        report[tag] = {'misfits': res, 'best_global_shift_s': best[0], 'per_station_shift_median_s': float(np.median(shifts)),
                       'shifts': dict(zip(sta, shifts.tolist())), 'cc': dict(zip(sta, cc.tolist()))}
    json.dump(report, open(os.path.join(INV, 'diagnostics', 'diag_shift_scale.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
