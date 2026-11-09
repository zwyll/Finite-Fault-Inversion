#!/bin/bash
# Compare the eight 2024-04-22/23 aftershocks (processed records in obs/<event>/) with the reciprocity point-source
# synthetics at the nearest stored receiver (syn_<event>_rec<N>.npz); bands 0.05-0.25, 0.25-0.5, 0.5-1 Hz.
cd "$(dirname "$0")"
PY=~/venvs/ffi/bin/python
for s in syn_2024*_rec*.npz; do
  ev=$(echo $s | sed 's/syn_\([0-9]*\)_rec.*/\1/')
  test -f obs/$ev/obs_velocity_raw.txt || { echo "$ev: no processed data"; continue; }
  $PY compare_aftershock.py --obs obs/$ev --syn $s --tag $ev --max-shift 2.0 2>&1 | grep -v "^$"
done
