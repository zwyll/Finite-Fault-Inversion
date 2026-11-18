#!/bin/bash
# Pull a finished 2 Hz case's stations from Horizon and run the standard evaluation:
#   late-motion/CPML check (1-2 Hz, vs bb2_r16_rs07), compare_bb in four bands, spectral ratio vs frequency.
#   usage: bash eval_bb2.sh <case>   (e.g. bb2_r16_rs07_dx05)
set -euo pipefail
C=${1:?case}
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE"
PY=~/venvs/ffi/bin/python
R=<user>@staff.horizon.tacc.utexas.edu
D=/scratch/<group>/<user>/hercules/Fault-Inversion/Hualien2024/broadband/cases/$C
mkdir -p $C/stations
rsync -aq --compress $R:$D/outputfiles/stations/ $C/stations/
scp -q $R:$D/completion.json $C/ 2>/dev/null || true
echo "== $C: $(ls $C/stations | wc -l) station files; $(cat $C/completion.json 2>/dev/null)"
echo "== late motion 1-2 Hz vs bb2_r16_rs07"
$PY check_late_motion.py --stations $C/stations --ref bb2_r16_rs07/stations --band 1.0 2.0 | head -7
echo "== compare_bb (4 bands)"
$PY compare_bb.py --stations $C/stations --obs ../runs_v2/run16_smear/d_smear7 --lf rupture_r16d_rs07_dx1/lf_check_r16d_rs07.npz --bands 0.05-0.25,0.25-0.5,0.5-1.0,1.0-2.0 --tag $C | grep "|all\|wrote"
echo "== spectral ratio"
$PY spectral_ratio.py compare_${C}_traces.npz --tag $C | tail -n 20
