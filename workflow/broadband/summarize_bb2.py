#!/usr/bin/env python
"""Tables of the 2 Hz (and selected 1 Hz) Hercules cases vs data from compare_<case>.json summaries (medians over
the used stations, synthetic/observed). FAS H = geometric mean over E and N, FAS Z = vertical, PGV H = geometric mean
of the E and N peaks, dur = 5-95 % Arias duration of the three-component energy, cc LF = 0.05-0.25 Hz cross-correlation."""
import json, sys, os
cases = sys.argv[1:] or ["bb_r16_rs07_4band", "bb2_r16_rs07", "bb2_r16_rs07_q05b", "bb2_r16_rs07_dx05", "bb2_r16_rs07_dx05_s2",
                         "bb2_r16_rs07_dx025", "bb2_r16_rs07_dx0125", "bb2_r16_rs05_dx05", "bb2_r16_rs05_dx025"]
bands = ["0.05-0.25", "0.25-0.5", "0.5-1", "1-2"]
summ = {}
for c in cases:
    f = f"compare_{c}.json"
    if os.path.exists(f):
        summ[c] = json.load(open(f))["summary"]
def cell(c, b, key):
    s = summ.get(c)
    return f"{s[b + '|all'][key]:.2f}" if s and b + "|all" in s and key in s[b + "|all"] else "-"
for title, cols in (("Fourier amplitude spectrum ratio", (("FAS H", "fas_ratio_h_median"), ("FAS Z", "fas_ratio_z_median"))),
                    ("Peak velocity and duration ratio", (("PGV H", "pgv_ratio_median"), ("PGV Z", "pgv_z_ratio_median"), ("dur", "dur_ratio_median")))):
    print(f"\n**{title}**\n")
    print("| case | " + " | ".join(f"{lab} {b}" for lab, _ in cols for b in bands) + (" | cc LF |" if title.startswith("Peak") else " |"))
    print("|---|" + "---|" * (len(cols) * len(bands) + (1 if title.startswith("Peak") else 0)))
    for c in cases:
        row = [c] + [cell(c, b, key) for _, key in cols for b in bands]
        if title.startswith("Peak"):
            s = summ.get(c); row.append(f"{s['0.05-0.25|all'].get('cc_median', float('nan')):.2f}" if s else "-")
        print("| " + " | ".join(row) + " |")
