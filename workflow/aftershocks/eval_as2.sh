#!/bin/bash
# Evaluate a Hercules 2 Hz point-source aftershock run: pull stations from Horizon, compare_bb (4 bands, H/Z metrics) and
# compare_aftershock (time shifts, cc, amplitude, duration) against the processed records.   bash eval_as2.sh <case> <event>
set -euo pipefail
C=${1:?case}; EV=${2:?event yyyymmddHHMMSS}
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE"
PY=~/venvs/ffi/bin/python; R=<user>@staff.horizon.tacc.utexas.edu
D=/scratch/<group>/<user>/hercules/Fault-Inversion/Hualien2024/broadband/cases/$C
mkdir -p ../broadband/$C/stations; rsync -aq --compress $R:$D/outputfiles/stations/ ../broadband/$C/stations/; scp -q $R:$D/completion.json ../broadband/$C/ 2>/dev/null || true
echo "== $C ($EV): $(ls ../broadband/$C/stations | wc -l) station files; $(cat ../broadband/$C/completion.json 2>/dev/null)"
echo "== compare_bb (4 bands, syn/obs)"
$PY ../broadband/compare_bb.py --stations ../broadband/$C/stations --obs obs/$EV --bands 0.05-0.25,0.25-0.5,0.5-1.0,1.0-2.0 --tag $C | grep "|all\|wrote"
echo "== compare_aftershock (shifts, cc, H/Z, duration)"
$PY hercules_to_syn_npz.py --stations ../broadband/$C/stations --event $EV --out syn_${EV}_hercules2hz.npz
$PY compare_aftershock.py --obs obs/$EV --syn syn_${EV}_hercules2hz.npz --tag ${EV}_h2 --bands 0.05-0.25,0.25-0.5,0.5-1.0,1.0-2.0 --max-shift 2.0 | grep -v "^$"
